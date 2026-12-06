// swift-tools-version: 6.4
import PackageDescription

let package = Package(
    name: "GlassworkKit",
    platforms: [
        .iOS("26.0"),
        .macOS("15.0"),
    ],
    products: [
        .library(
            name: "GlassworkCore",
            targets: ["GlassworkCore"]
        ),
    ],
    targets: [
        .target(
            name: "GlassworkCore"
        ),
        .testTarget(
            name: "GlassworkCoreTests",
            dependencies: ["GlassworkCore"],
            resources: [
                .copy("Fixtures"),
            ]
        ),
    ]
)
