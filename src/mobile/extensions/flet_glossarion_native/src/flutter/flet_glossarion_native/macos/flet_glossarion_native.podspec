#
# CocoaPods spec for the macOS part of flet_glossarion_native (Flet Mini:
# UserNotifications only). Flutter 3.44 prefers
# macos/flet_glossarion_native/Package.swift (Swift Package Manager); this spec
# is used when SwiftPM is disabled. Both compile the same sources.
#
Pod::Spec.new do |s|
  s.name             = 'flet_glossarion_native'
  s.version          = '0.1.0'
  s.summary          = 'Glossarion native services for Flet (macOS notifications).'
  s.description      = <<-DESC
Local notifications (UserNotifications) for the macOS build of the Glossarion
Flet app.
                       DESC
  s.homepage         = 'https://github.com/Shirochi-stack/Glossarion'
  s.license          = { :type => 'AGPL-3.0' }
  s.author           = { 'Glossarion contributors' => 'https://github.com/Shirochi-stack/Glossarion' }
  s.source           = { :path => '.' }
  s.source_files     = 'flet_glossarion_native/Sources/flet_glossarion_native/**/*.swift'
  s.dependency 'FlutterMacOS'
  s.platform         = :osx, '10.15'
  s.frameworks       = 'UserNotifications'
  s.pod_target_xcconfig = { 'DEFINES_MODULE' => 'YES' }
  s.swift_version = '5.0'
end
