#!/bin/bash
# Build libptts_ffi.so (Gradium Phonon, CPU engine, C interface ptts.h) for Android and put it in
# chopstick/src/main/jniLibs/<abi>/, where the Android Gradle plugin packages it into the AAR.
#
#   ./scripts/build_ptts.sh              # arm64-v8a (phones)
#   ABIS="arm64-v8a x86_64" ./scripts/build_ptts.sh   # also the x86 emulator
#
# Needs: rustup (with a stable toolchain), the Android NDK, network access on the first run.
# User-local side effects: `rustup target add aarch64-linux-android`, `cargo install cargo-ndk`.
# Everything else stays inside android/third_party/ and android/chopstick/src/main/jniLibs/.
#
# Environment:
#   PTTS_SRC        an existing xn-ptts checkout to build instead of cloning one
#   PTTS_REV        the xn-ptts commit to build (default: the one this port was written against)
#   ANDROID_NDK_HOME  default: the newest NDK under $ANDROID_HOME/ndk
#   ARM64_FEATURES  default "+dotprod,+fp16" (ARMv8.2, phones since ~2019). Set it empty to run
#                   on older phones, slower.
set -euo pipefail
HERE="$(cd "$(dirname "$0")/.." && pwd)"

PTTS_REV="${PTTS_REV:-0fbffa0444ec0b55190dc26397d476887fa16227}"
PTTS_SRC="${PTTS_SRC:-$HERE/third_party/xn-ptts}"
ABIS="${ABIS:-arm64-v8a}"
OUT="$HERE/chopstick/src/main/jniLibs"

# rustup's cargo must come first: a Homebrew cargo cannot see rustup's Android targets.
export PATH="$HOME/.cargo/bin:$PATH"
command -v rustup >/dev/null || { echo "rustup not found (https://rustup.rs)" >&2; exit 1; }

ANDROID_HOME="${ANDROID_HOME:-$HOME/Library/Android/sdk}"
if [ -z "${ANDROID_NDK_HOME:-}" ]; then
    ANDROID_NDK_HOME="$(ls -d "$ANDROID_HOME"/ndk/* 2>/dev/null | sort -V | tail -1)"
fi
[ -d "${ANDROID_NDK_HOME:-}" ] || { echo "no NDK found; set ANDROID_NDK_HOME" >&2; exit 1; }
export ANDROID_NDK_HOME
echo "NDK: $ANDROID_NDK_HOME"

if [ ! -d "$PTTS_SRC/ptts-ffi" ]; then
    mkdir -p "$(dirname "$PTTS_SRC")"
    git clone https://github.com/gradium-ai/xn-ptts "$PTTS_SRC"
    git -C "$PTTS_SRC" checkout --quiet "$PTTS_REV"
fi
echo "xn-ptts: $PTTS_SRC @ $(git -C "$PTTS_SRC" rev-parse --short HEAD 2>/dev/null || echo unknown)"

TARGETS=()
NDK_ARGS=()
for abi in $ABIS; do
    case "$abi" in
        arm64-v8a) TARGETS+=(aarch64-linux-android) ;;
        x86_64) TARGETS+=(x86_64-linux-android) ;;
        *) echo "unsupported ABI $abi (xn-ptts builds arm64-v8a and x86_64 only)" >&2; exit 1 ;;
    esac
    NDK_ARGS+=(-t "$abi")
done
rustup target add "${TARGETS[@]}"
cargo ndk --version >/dev/null 2>&1 || cargo install cargo-ndk --locked

# Same flags as xn-ptts/android/build.sh. xn picks its kernels at compile time, so the CPU
# features are fixed here. They replace the checkout's .cargo/config.toml target-cpu=native.
# 16 KB pages: required by Google Play from Android 15.
ARM64_FEATURES="${ARM64_FEATURES-+dotprod,+fp16}"
COMMON="-C strip=symbols -C link-arg=-Wl,-z,max-page-size=16384"
export CARGO_TARGET_AARCH64_LINUX_ANDROID_RUSTFLAGS="$COMMON -C target-cpu=generic${ARM64_FEATURES:+ -C target-feature=$ARM64_FEATURES}"
export CARGO_TARGET_X86_64_LINUX_ANDROID_RUSTFLAGS="$COMMON -C target-cpu=x86-64"
unset RUSTFLAGS CARGO_ENCODED_RUSTFLAGS

STAGE="$PTTS_SRC/target/chopstick-jniLibs"
rm -rf "$STAGE"
(cd "$PTTS_SRC" && cargo ndk "${NDK_ARGS[@]}" -o "$STAGE" build --release -p ptts-ffi)

for abi in $ABIS; do
    mkdir -p "$OUT/$abi"
    cp "$STAGE/$abi/libptts_ffi.so" "$OUT/$abi/libptts_ffi.so"
done
ls -lh "$OUT"/*/libptts_ffi.so
