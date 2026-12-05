// swift-tools-version: 5.9
// Swift Package Manager manifest of the macOS part (Flet Mini): notifications only,
// see GlossarionNativeMacPlugin.swift. flet_glossarion_native.podspec covers
// CocoaPods builds. Same layout as ios/flet_glossarion_native/Package.swift.

import PackageDescription

let package = Package(
    name: "flet_glossarion_native",
    platforms: [
        .macOS("10.15")
    ],
    products: [
        .library(name: "flet-glossarion-native", targets: ["flet_glossarion_native"])
    ],
    dependencies: [
        .package(name: "FlutterFramework", path: "../FlutterFramework")
    ],
    targets: [
        .target(
            name: "flet_glossarion_native",
            dependencies: [
                .product(name: "FlutterFramework", package: "FlutterFramework")
            ],
            resources: []
        )
    ]
)
