#!/usr/bin/env bash
set -euo pipefail
MODE="${1:-run}"
APP_NAME=Caramelize
BUNDLE_ID=com.rawcontext.caramelize
APP_VERSION="${CARAMELIZE_VERSION:-0.1.0}"
BUILD_NUMBER="${CARAMELIZE_BUILD:-1}"
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"
if [[ "$(uname -s)-$(uname -m)" != Darwin-arm64 ]]; then
    echo "Caramelize requires an Apple Silicon Mac." >&2
    exit 1
fi
case "$MODE" in
    run|--build|--archive|--debug|debug|--logs|logs|--telemetry|telemetry|--verify|verify) ;;
    *) echo "usage: $0 [run|--build|--archive|--debug|--logs|--telemetry|--verify]" >&2; exit 2 ;;
esac
mkdir -p "$ROOT_DIR/dist"
STAGE="$(mktemp -d "$ROOT_DIR/dist/.stage.XXXXXX")"
trap 'rm -rf "$STAGE"' EXIT
APP_BUNDLE="$STAGE/$APP_NAME.app"
CONTENTS="$APP_BUNDLE/Contents"
RES="$CONTENTS/Resources"
RUNTIME="$RES/Runtime"
configuration=release
swift_flags=(-Xlinker -dead_strip)
if [[ "$MODE" == "--debug" || "$MODE" == "debug" ]]; then
    configuration=debug
    swift_flags=()
fi
swift build -c "$configuration" ${swift_flags[@]+"${swift_flags[@]}"} --product "$APP_NAME"
BIN="$(swift build -c "$configuration" ${swift_flags[@]+"${swift_flags[@]}"} --show-bin-path)/$APP_NAME"
mkdir -p "$CONTENTS/MacOS" "$RUNTIME/bin"
cp "$BIN" "$CONTENTS/MacOS/$APP_NAME"
xcrun swiftc -parse-as-library -O -whole-module-optimization -target arm64-apple-macosx26.0 \
    macOS/AppleSpeech.swift -o "$RUNTIME/bin/apple-speech"
if [[ "$configuration" == "release" ]]; then
    /usr/bin/strip -x "$CONTENTS/MacOS/$APP_NAME" "$RUNTIME/bin/apple-speech"
fi

# uv only runs at build time. Use a private, verified copy if it isn't installed.
if command -v uv >/dev/null && uv --version >/dev/null 2>&1; then
    runner=uv
else
    version=0.13.9
    cache="${XDG_CACHE_HOME:-$HOME/Library/Caches}/caramelize/uv-$version"
    runner="$cache/uv"
    if [[ ! -x "$runner" ]]; then
        mkdir -p "$cache"
        curl -fsSL --retry 3 -o "$STAGE/uv.tar.gz" \
            "https://github.com/astral-sh/uv/releases/download/$version/uv-aarch64-apple-darwin.tar.gz"
        (
            cd "$STAGE"
            echo "5aeca67f2283f75235de40d0bd9c0a5bbc5fce23b6d48b3bf9fa1b2db08382ca  uv.tar.gz" | shasum -a 256 -c -
            tar -xzf uv.tar.gz uv-aarch64-apple-darwin/uv
            mv uv-aarch64-apple-darwin/uv "$runner"
        )
    fi
fi
"$runner" venv --managed-python --python 3.12 "$STAGE/deps"
"$runner" pip sync --python "$STAGE/deps/bin/python" --require-hashes --only-binary=:all: --strict tools/requirements.txt
"$STAGE/deps/bin/python" -I -B tools/bundle_runtime.py "$RES"
cat > "$CONTENTS/Info.plist" <<PLIST
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0"><dict>
<key>CFBundleExecutable</key><string>$APP_NAME</string>
<key>CFBundleName</key><string>$APP_NAME</string>
<key>CFBundleDisplayName</key><string>$APP_NAME</string>
<key>CFBundleIconFile</key><string>AppIcon</string>
<key>CFBundleIdentifier</key><string>$BUNDLE_ID</string>
<key>CFBundlePackageType</key><string>APPL</string>
<key>CFBundleShortVersionString</key><string>$APP_VERSION</string>
<key>CFBundleVersion</key><string>$BUILD_NUMBER</string>
<key>LSApplicationCategoryType</key><string>public.app-category.productivity</string>
<key>LSMinimumSystemVersion</key><string>26.0</string>
<key>NSPrincipalClass</key><string>NSApplication</string>
<key>NSMicrophoneUsageDescription</key><string>Speak with $APP_NAME using your microphone. Transcription runs on your Mac.</string>
<key>NSSpeechRecognitionUsageDescription</key><string>Transcribe your spoken questions on this Mac.</string>
<key>NSLocalNetworkUsageDescription</key><string>Connect to the API tools you choose on your local network.</string>
<key>NSAppTransportSecurity</key><dict><key>NSAllowsLocalNetworking</key><true/></dict>
</dict></plist>
PLIST
if [[ -e "$RES/Models" || -n "$(find "$RES" -name '*.safetensors' -print -quit)" ]]; then
    echo "Model weights must stay outside the app." >&2
    exit 1
fi
/usr/bin/codesign --force --sign - --identifier "$BUNDLE_ID" "$APP_BUNDLE"
/usr/bin/codesign --verify --deep --strict "$APP_BUNDLE"
if [[ "$MODE" == "--archive" ]]; then
    # Package separately so a release build never restarts the development app.
    OUTPUT="$ROOT_DIR/dist/Release"
    mkdir -p "$OUTPUT"
    /usr/bin/ditto -c -k --sequesterRsrc --keepParent "$APP_BUNDLE" "$STAGE/$APP_NAME.zip"
    rm -rf "$OUTPUT/$APP_NAME.app"
    mv "$APP_BUNDLE" "$STAGE/$APP_NAME.zip" "$OUTPUT/"
    printf 'Local test archive (ad hoc signed): %s\n' "$OUTPUT/$APP_NAME.zip"
    exit 0
fi
if [[ "$MODE" != "--build" ]]; then
    pkill -x "$APP_NAME" >/dev/null 2>&1 || true
fi
rm -rf "$ROOT_DIR/dist/$APP_NAME.app"
mv "$APP_BUNDLE" "$ROOT_DIR/dist/"
APP_BUNDLE="$ROOT_DIR/dist/$APP_NAME.app"
open_app() { /usr/bin/open -n "$APP_BUNDLE"; }
case "$MODE" in
    run) open_app ;;
    --build) printf '%s\n' "$APP_BUNDLE" ;;
    --debug|debug) lldb -- "$APP_BUNDLE/Contents/MacOS/$APP_NAME" ;;
    --logs|logs) open_app; /usr/bin/log stream --info --style compact --predicate "process == \"$APP_NAME\"" ;;
    --telemetry|telemetry) open_app; /usr/bin/log stream --info --style compact --predicate "subsystem == \"$BUNDLE_ID\"" ;;
    --verify|verify) open_app; sleep 2; pgrep -x "$APP_NAME" >/dev/null ;;
esac
