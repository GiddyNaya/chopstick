#!/bin/sh
# Fetch the things the Swift package needs that are not in the repository:
#
#   Frameworks/llama.xcframework      llama.cpp for iOS and macOS (it has no Swift package)
#   Vendor/moonshine-swift/           Moonshine's Swift package, with its binary repackaged
#   Models/phonon-31m-en-coreml/      Phonon's voice as Core ML models, with the 42 voices
#
# Each is pinned to a release and checked against a SHA-256. Safe to re-run.
#
# Why Moonshine is repackaged: its XCFramework and Phonon's both keep a
# `module.modulemap` at the top of their headers folder. Xcode copies both to the
# same place and stops with "Multiple commands produce .../include/module.modulemap".
# Moving Moonshine's headers one folder down (Headers/Moonshine/) removes the clash.
set -eu
cd "$(dirname "$0")/.."

LLAMA_TAG=b13400
LLAMA_SHA=0dd5f5b08907fbe17bcb0168c0574c07decd0e44dce7c8f54bb873a28f35c664
MOONSHINE_TAG=v0.1.6
MOONSHINE_SHA=ab5adaf75d328eb87db72bc87efb8cf84c7d5220f1c8ed8819a9a85edf3efc33
PHONON_TAG=v0.9.0
PHONON_SHA=4019f3cda8e9922872243e5fdbcf33b359ff47f09b66050d7715f993450a4d14

# Set CHOPSTICK_DOWNLOADS to a folder of already-downloaded archives to skip the network.
fetch() {  # url, sha256, output file
  local_copy="${CHOPSTICK_DOWNLOADS:-}/$(basename "$1")"
  if [ -n "${CHOPSTICK_DOWNLOADS:-}" ] && [ -f "$local_copy" ]; then
    cp "$local_copy" "$3"
  else
    curl -fsSL --retry 5 --retry-delay 2 --retry-all-errors -C - -o "$3" "$1"
  fi
  echo "$2  $3" | shasum -a 256 -c - >/dev/null || { echo "checksum mismatch for $3" >&2; exit 1; }
}

work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT

if [ ! -d Frameworks/llama.xcframework ]; then
  echo "llama.cpp $LLAMA_TAG…"
  fetch "https://github.com/ggml-org/llama.cpp/releases/download/$LLAMA_TAG/llama-$LLAMA_TAG-xcframework.zip" \
        "$LLAMA_SHA" "$work/llama.zip"
  unzip -q "$work/llama.zip" -d "$work/llama"
  mkdir -p Frameworks
  mv "$work/llama/build-apple/llama.xcframework" Frameworks/
fi

if [ ! -f Vendor/moonshine-swift/Package.swift ]; then
  echo "Moonshine Swift $MOONSHINE_TAG…"
  rm -rf Vendor/moonshine-swift
  mkdir -p Vendor
  git -c advice.detachedHead=false clone -q --depth 1 --branch "$MOONSHINE_TAG" \
      https://github.com/moonshine-ai/moonshine-swift.git "$work/moonshine-swift"
  fetch "https://github.com/moonshine-ai/moonshine-swift/releases/download/$MOONSHINE_TAG/Moonshine.xcframework.zip" \
        "$MOONSHINE_SHA" "$work/moonshine.zip"
  unzip -q "$work/moonshine.zip" -d "$work/moonshine"
  framework=$(find "$work/moonshine" -name Moonshine.xcframework -maxdepth 3 | head -1)
  for headers in "$framework"/*/Headers; do
    mkdir "$headers/Moonshine"
    find "$headers" -maxdepth 1 -type f -exec mv {} "$headers/Moonshine/" \;
  done
  mkdir -p Vendor/moonshine-swift
  mv "$work/moonshine-swift/Sources" Vendor/moonshine-swift/
  for notice in "$work"/moonshine-swift/LICENSE*; do
    [ -f "$notice" ] && cp "$notice" Vendor/moonshine-swift/
  done
  mv "$framework" Vendor/moonshine-swift/Moonshine.xcframework
  cat > Vendor/moonshine-swift/Package.swift <<'MANIFEST'
// swift-tools-version: 6.0
// Moonshine Voice for Swift, as released, with the binary taken from this folder
// (see ../../scripts/fetch_frameworks.sh for why).
import PackageDescription

let package = Package(
    name: "moonshine-swift",
    platforms: [.iOS(.v15), .macOS(.v13)],
    products: [.library(name: "MoonshineVoice", type: .static, targets: ["MoonshineVoice"])],
    targets: [
        .binaryTarget(name: "Moonshine", path: "Moonshine.xcframework"),
        .target(
            name: "MoonshineVoice",
            dependencies: ["Moonshine"],
            path: "Sources/MoonshineVoice",
            linkerSettings: [.linkedLibrary("c++")]
        ),
    ],
    swiftLanguageModes: [.v5]
)
MANIFEST
fi

if [ ! -f Models/phonon-31m-en-coreml/bundle.json ]; then
  echo "Phonon 31m Core ML bundle $PHONON_TAG…"
  fetch "https://github.com/gradium-ai/xn-ptts/releases/download/$PHONON_TAG/phonon-31m-en-coreml.zip" \
        "$PHONON_SHA" "$work/phonon.zip"
  unzip -q "$work/phonon.zip" -d "$work/phonon"
  mkdir -p Models
  rm -rf Models/phonon-31m-en-coreml
  mv "$work/phonon/phonon-31m-en" Models/phonon-31m-en-coreml
fi

echo "ready: Frameworks/llama.xcframework, Vendor/moonshine-swift, Models/phonon-31m-en-coreml"
