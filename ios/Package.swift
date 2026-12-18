// swift-tools-version: 6.0
import PackageDescription

// Chopstick v1 for iOS and macOS.
//
//   ChopstickCore       the pipeline logic, pure Swift: config, turn detection, sentence
//                       chunking, the streaming conversation. No model runtimes; unit-tested.
//   ChopstickRuntimes   the three networks: Moonshine (speech recognition), llama.cpp
//                       (reasoning) and Phonon (speech). `import ChopstickRuntimes` is all an
//                       app needs.
//   chopstick-demo      a macOS command-line check that runs the whole model on a WAV file.
//
// Run `scripts/fetch_frameworks.sh` once before the first build. It fetches
// llama.cpp's XCFramework (llama.cpp publishes no Swift package) into Frameworks/
// and Moonshine's Swift package into Vendor/, repackaged so that it can be linked
// in the same Xcode build as Phonon (the script explains why).
let package = Package(
    name: "Chopstick",
    // Phonon's Core ML models need iOS 18 / macOS 15, on Apple silicon.
    platforms: [.iOS(.v18), .macOS(.v15)],
    products: [
        .library(name: "ChopstickCore", targets: ["ChopstickCore"]),
        .library(name: "ChopstickRuntimes", targets: ["ChopstickRuntimes"]),
    ],
    dependencies: [
        .package(path: "Vendor/moonshine-swift"),
        .package(url: "https://github.com/gradium-ai/xn-ptts.git", exact: "0.9.0"),
    ],
    targets: [
        .target(name: "ChopstickCore"),
        .binaryTarget(name: "llama", path: "Frameworks/llama.xcframework"),
        .target(
            name: "ChopstickRuntimes",
            dependencies: [
                "ChopstickCore",
                "llama",
                .product(name: "MoonshineVoice", package: "moonshine-swift"),
                .product(name: "ptts", package: "xn-ptts"),
            ]
        ),
        .executableTarget(name: "chopstick-demo", dependencies: ["ChopstickRuntimes"]),
        .testTarget(name: "ChopstickCoreTests", dependencies: ["ChopstickCore"]),
    ],
    swiftLanguageModes: [.v5]
)
