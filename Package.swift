// swift-tools-version: 6.2
import PackageDescription

let package = Package(
    name: "Caramelize",
    platforms: [.macOS(.v26)],
    products: [.executable(name: "Caramelize", targets: ["CaramelLive"])],
    targets: [
        .executableTarget(name: "CaramelLive", path: "macOS/Sources/CaramelLive"),
        .testTarget(name: "CaramelLiveTests", dependencies: ["CaramelLive"], path: "macOS/Tests/CaramelLiveTests"),
    ],
    swiftLanguageModes: [.v5]
)
