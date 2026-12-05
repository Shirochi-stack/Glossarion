import AppKit
import FlutterMacOS
import UserNotifications

/// Flet Mini for macOS: the notification part of the GlossarionNative contract
/// (desktop_notifications.dart sends init / show / cancel here), with the same
/// method names, arguments and `notification` events as the iOS plugin
/// (GlossarionNativePlugin.swift). Every other method is not implemented: the
/// Dart side answers its default.
///
/// The plugin is the notification center's delegate (the Flutter macOS app
/// delegate does not forward UNUserNotificationCenterDelegate calls to plugins),
/// so it is set at registration, before the app finishes launching, which is
/// when macOS delivers the click that launched the app.
public class GlossarionNativeMacPlugin: NSObject, FlutterPlugin, UNUserNotificationCenterDelegate {
  private static let channelName = "glossarion_native/platform"
  private static let notificationIdKey = "glossarion_id"
  private static let notificationPayloadKey = "glossarion_payload"
  private static let notificationQuietKey = "glossarion_quiet"
  private static let notificationRequestPrefix = "glossarion."

  /// UNUserNotificationCenter keeps its delegate weakly.
  private static var instance: GlossarionNativeMacPlugin?

  private var channel: FlutterMethodChannel?
  private var dartAttached = false
  private var pendingNotifications: [[String: Any]] = []
  private var launchNotification: [String: Any]?
  private var categories: [String: UNNotificationCategory] = [:]

  public static func register(with registrar: FlutterPluginRegistrar) {
    let plugin = GlossarionNativeMacPlugin()
    let channel = FlutterMethodChannel(name: channelName, binaryMessenger: registrar.messenger)
    plugin.channel = channel
    registrar.addMethodCallDelegate(plugin, channel: channel)
    instance = plugin
    let center = UNUserNotificationCenter.current()
    if center.delegate == nil {
      center.delegate = plugin
    }
  }

  // MARK: - Method channel

  public func handle(_ call: FlutterMethodCall, result: @escaping FlutterResult) {
    let args = call.arguments as? [String: Any] ?? [:]
    switch call.method {
    case "attach":
      dartAttached = true
      var response: [String: Any] = ["notifications": pendingNotifications]
      if let launch = launchNotification {
        response["launch_notification"] = launch
      }
      pendingNotifications.removeAll()
      result(response)
    case "init_notifications":
      initNotifications(requestPermission: (args["request_permission"] as? Bool) == true, result: result)
    case "show_notification":
      showNotification(args, result: result)
    case "cancel_notification":
      if let id = GlossarionNativeMacPlugin.intValue(args["id"]) {
        let identifier = GlossarionNativeMacPlugin.notificationRequestPrefix + String(id)
        let center = UNUserNotificationCenter.current()
        center.removePendingNotificationRequests(withIdentifiers: [identifier])
        center.removeDeliveredNotifications(withIdentifiers: [identifier])
      }
      result(nil)
    case "get_platform_info":
      UNUserNotificationCenter.current().getNotificationSettings { settings in
        let status = settings.authorizationStatus
        let enabled = status == .authorized || status == .provisional
        DispatchQueue.main.async {
          result([
            "platform": "macos",
            "notifications_enabled": enabled,
            "notification_status": GlossarionNativeMacPlugin.describe(status),
          ])
        }
      }
    default:
      result(FlutterMethodNotImplemented)
    }
  }

  // MARK: - Notifications

  private func initNotifications(requestPermission: Bool, result: @escaping FlutterResult) {
    let center = UNUserNotificationCenter.current()
    if requestPermission {
      center.requestAuthorization(options: [.alert, .sound, .badge]) { granted, _ in
        DispatchQueue.main.async {
          result(granted)
        }
      }
    } else {
      center.getNotificationSettings { settings in
        let status = settings.authorizationStatus
        let enabled = status == .authorized || status == .provisional
        DispatchQueue.main.async {
          result(enabled)
        }
      }
    }
  }

  private func showNotification(_ args: [String: Any], result: @escaping FlutterResult) {
    guard let id = GlossarionNativeMacPlugin.intValue(args["id"]) else {
      result(false)
      return
    }
    let silent = (args["silent"] as? Bool) == true
    let content = UNMutableNotificationContent()
    content.title = args["title"] as? String ?? ""
    content.body = args["body"] as? String ?? ""
    if let thread = args["channel_id"] as? String, !thread.isEmpty {
      content.threadIdentifier = thread
    }
    var userInfo: [AnyHashable: Any] = [GlossarionNativeMacPlugin.notificationIdKey: id]
    if let payload = args["payload"] as? String {
      userInfo[GlossarionNativeMacPlugin.notificationPayloadKey] = payload
    }
    if silent {
      // Progress updates replace the shown notification without a new banner.
      userInfo[GlossarionNativeMacPlugin.notificationQuietKey] = true
    }
    content.userInfo = userInfo
    if let progress = args["progress"] as? [Any], progress.count == 2,
       let done = GlossarionNativeMacPlugin.intValue(progress[0]),
       let total = GlossarionNativeMacPlugin.intValue(progress[1]), total > 0 {
      content.subtitle = "\(done)/\(total)"
    }
    if !silent {
      content.sound = .default
    }
    if #available(macOS 12.0, *), silent {
      content.interruptionLevel = .passive
    }
    if let actions = args["actions"] as? [[String: Any]], !actions.isEmpty {
      content.categoryIdentifier = registerCategory(actions)
    }
    let request = UNNotificationRequest(
      identifier: GlossarionNativeMacPlugin.notificationRequestPrefix + String(id),
      content: content,
      trigger: nil
    )
    UNUserNotificationCenter.current().add(request) { error in
      let ok = error == nil
      DispatchQueue.main.async {
        result(ok)
      }
    }
  }

  private func registerCategory(_ actions: [[String: Any]]) -> String {
    var notificationActions: [UNNotificationAction] = []
    var ids: [String] = []
    for action in actions {
      guard let actionId = action["id"] as? String, !actionId.isEmpty else { continue }
      let title = action["title"] as? String ?? actionId
      notificationActions.append(
        UNNotificationAction(identifier: actionId, title: title, options: [.foreground])
      )
      ids.append(actionId)
    }
    let identifier = "glossarion.category." + ids.joined(separator: ".")
    if categories[identifier] == nil {
      categories[identifier] = UNNotificationCategory(
        identifier: identifier,
        actions: notificationActions,
        intentIdentifiers: [],
        options: []
      )
      UNUserNotificationCenter.current().setNotificationCategories(Set(categories.values))
    }
    return identifier
  }

  // MARK: - UNUserNotificationCenterDelegate

  public func userNotificationCenter(
    _ center: UNUserNotificationCenter,
    willPresent notification: UNNotification,
    withCompletionHandler completionHandler: @escaping (UNNotificationPresentationOptions) -> Void
  ) {
    let userInfo = notification.request.content.userInfo
    guard userInfo[GlossarionNativeMacPlugin.notificationIdKey] != nil else {
      completionHandler([])
      return
    }
    let quiet = (userInfo[GlossarionNativeMacPlugin.notificationQuietKey] as? Bool) == true
    if #available(macOS 11.0, *) {
      completionHandler(quiet ? [.list] : [.banner, .list, .sound])
    } else {
      completionHandler(quiet ? [] : [.alert, .sound])
    }
  }

  public func userNotificationCenter(
    _ center: UNUserNotificationCenter,
    didReceive response: UNNotificationResponse,
    withCompletionHandler completionHandler: @escaping () -> Void
  ) {
    let userInfo = response.notification.request.content.userInfo
    guard let id = GlossarionNativeMacPlugin.intValue(userInfo[GlossarionNativeMacPlugin.notificationIdKey]) else {
      completionHandler()
      return
    }
    var event: [String: Any] = [
      "notification_id": id,
      "launched_app": !dartAttached,
    ]
    if let payload = userInfo[GlossarionNativeMacPlugin.notificationPayloadKey] as? String {
      event["payload"] = payload
    }
    let action = response.actionIdentifier
    if action != UNNotificationDefaultActionIdentifier && action != UNNotificationDismissActionIdentifier {
      event["action_id"] = action
    }
    if action != UNNotificationDismissActionIdentifier {
      NSApp.activate(ignoringOtherApps: true)
      NSApp.windows.first { $0.canBecomeMain }?.makeKeyAndOrderFront(nil)
    }
    deliverNotification(event)
    completionHandler()
  }

  private func deliverNotification(_ event: [String: Any]) {
    if dartAttached, let channel = channel {
      channel.invokeMethod("notification", arguments: event)
    } else if launchNotification == nil {
      launchNotification = event
    } else {
      pendingNotifications.append(event)
    }
  }

  // MARK: - Helpers

  private static func intValue(_ value: Any?) -> Int? {
    if let number = value as? NSNumber {
      return number.intValue
    }
    if let text = value as? String {
      return Int(text)
    }
    return nil
  }

  private static func describe(_ status: UNAuthorizationStatus) -> String {
    switch status {
    case .authorized:
      return "authorized"
    case .denied:
      return "denied"
    case .notDetermined:
      return "not_determined"
    case .provisional:
      return "provisional"
    default:
      return "unknown"
    }
  }
}
