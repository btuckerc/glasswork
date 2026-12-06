// swift-tools-version: 6.0
// macOS-only harness (Core ML + Core Image) for scripts/mini/oracle-compare.sh.
import PackageDescription

let package = Package(
    name: "oracle",
    platforms: [.macOS(.v15)],
    dependencies: [.package(path: "../../Packages/GlassworkKit")],
    targets: [
        .executableTarget(name: "oracle", dependencies: [.product(name: "GlassworkCore", package: "GlassworkKit")]),
    ]
)
