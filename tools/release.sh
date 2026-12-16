#!/usr/bin/env bash
# Build, Developer ID sign (inside-out with Hardened Runtime), notarize, staple,
# and Gatekeeper-verify Caramelize.app, Caramelize-<version>-arm64.dmg, and .zip.
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

APP_NAME="Caramelize"
TEAM_ID="${CARAMELIZE_TEAM_ID:-U65DCW9TAK}"
IDENTITY="${CARAMELIZE_SIGN_IDENTITY:-Developer ID Application: Raw Context LLC (${TEAM_ID})}"
NOTARY_PROFILE="${CARAMELIZE_NOTARY_PROFILE:-Rations}"
APP_VERSION="${CARAMELIZE_VERSION:-0.1.0}"
BUILD_NUMBER="${CARAMELIZE_BUILD:-1}"
ENTITLEMENTS="$ROOT_DIR/macOS/Caramelize.entitlements"
OUT_DIR="$ROOT_DIR/dist/Release"

if [[ "$(uname -s)-$(uname -m)" != Darwin-arm64 ]]; then
    echo "Caramelize releases must be built on Apple Silicon." >&2
    exit 1
fi

if [[ ! -f "$ENTITLEMENTS" ]]; then
    echo "Missing entitlements file: $ENTITLEMENTS" >&2
    exit 1
fi

if ! security find-identity -v -p codesigning | grep -Fq "$IDENTITY"; then
    echo "Signing identity not found in Keychain: $IDENTITY" >&2
    exit 1
fi

STAGE="$(mktemp -d "$ROOT_DIR/dist/.release.XXXXXX")"
trap 'rm -rf "$STAGE"' EXIT

echo "==> Building $APP_NAME $APP_VERSION (build $BUILD_NUMBER)…"
CARAMELIZE_VERSION="$APP_VERSION" CARAMELIZE_BUILD="$BUILD_NUMBER" \
    "$ROOT_DIR/tools/build_and_run.sh" --build >/dev/null

APP="$STAGE/$APP_NAME.app"
/usr/bin/ditto "$ROOT_DIR/dist/$APP_NAME.app" "$APP"

echo "==> Signing nested Mach-O binaries inside-out with Hardened Runtime…"
MACHO_LIST="$STAGE/machos.txt"
/usr/bin/python3 - "$APP" > "$MACHO_LIST" <<'PY'
import sys
from pathlib import Path

app = Path(sys.argv[1])
MAGICS = {
    b"\xcf\xfa\xed\xfe", b"\xfe\xed\xfa\xcf",
    b"\xce\xfa\xed\xfe", b"\xfe\xed\xfa\xce",
    b"\xca\xfe\xba\xbe", b"\xbe\xba\xfe\xca",
}
main_bins = {
    app / "Contents/MacOS/Caramelize",
    app / "Contents/Resources/Runtime/bin/apple-speech",
    app / "Contents/Resources/Runtime/bin/python3.12",
}
nested = []
for p in sorted(app.rglob("*")):
    if not p.is_file() or p.is_symlink() or p in main_bins:
        continue
    try:
        with p.open("rb") as f:
            if f.read(4) in MAGICS:
                nested.append(p)
    except OSError:
        continue
for p in nested:
    print(p)
PY

while IFS= read -r bin; do
    [[ -n "$bin" ]] || continue
    /usr/bin/codesign --force --sign "$IDENTITY" --options runtime --timestamp "$bin"
done < "$MACHO_LIST"

echo "==> Signing Runtime executables and main app bundle…"
/usr/bin/codesign --force --sign "$IDENTITY" --options runtime --timestamp \
    "$APP/Contents/Resources/Runtime/bin/apple-speech"
/usr/bin/codesign --force --sign "$IDENTITY" --options runtime --timestamp \
    "$APP/Contents/Resources/Runtime/bin/python3.12"
/usr/bin/codesign --force --sign "$IDENTITY" --options runtime --timestamp \
    --entitlements "$ENTITLEMENTS" "$APP"

echo "==> Verifying signatures, TeamIdentifier, and Hardened Runtime…"
verify_bin() {
    local target="$1"
    /usr/bin/codesign --verify --strict "$target"
    local info
    info="$(/usr/bin/codesign -dvv "$target" 2>&1)"
    if ! grep -Fq "TeamIdentifier=$TEAM_ID" <<<"$info"; then
        echo "Wrong TeamIdentifier on $target" >&2
        exit 1
    fi
    if ! grep -Eq "flags=.*runtime" <<<"$info"; then
        echo "Hardened runtime flag missing on $target" >&2
        exit 1
    fi
}

while IFS= read -r bin; do
    [[ -n "$bin" ]] || continue
    verify_bin "$bin"
done < "$MACHO_LIST"
verify_bin "$APP/Contents/Resources/Runtime/bin/apple-speech"
verify_bin "$APP/Contents/Resources/Runtime/bin/python3.12"
verify_bin "$APP"
/usr/bin/codesign --verify --deep --strict "$APP"

echo "==> Smoke-testing Hardened Runtime binaries before notarization…"
env -i PATH=/usr/bin:/bin HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 \
    "$APP/Contents/Resources/Runtime/bin/python3.12" -I -B -c \
    "import mlx.core, mlx_lm, numpy, soxr, tokenizers, safetensors, uvicorn, starlette, websockets, caramel_live.app; " \
    "from caramel_live.brain import lfm; from caramel_live.tts import upstream_mlx, mlx_scheduler; " \
    "print('SIGNED_PYTHON_RUNTIME_OK')"
speech_out="$("$APP/Contents/Resources/Runtime/bin/apple-speech" </dev/null)"
if [[ "$speech_out" != *'"ready":true'* ]]; then
    echo "Signed apple-speech smoke test failed: $speech_out" >&2
    exit 1
fi
echo "SIGNED_APPLE_SPEECH_OK"

notarize() {
    local path="$1"
    local attempt=1
    local no_s3=0
    while true; do
        echo "==> Submitting $(basename "$path") to Apple notary service (attempt $attempt)…"
        local out status=0
        if [[ "$no_s3" -eq 1 ]]; then
            out="$(xcrun notarytool submit "$path" --keychain-profile "$NOTARY_PROFILE" --wait --output-format json --no-s3-acceleration 2>&1)" || status=$?
        else
            out="$(xcrun notarytool submit "$path" --keychain-profile "$NOTARY_PROFILE" --wait --output-format json 2>&1)" || status=$?
        fi
        if [[ "$status" -eq 0 ]]; then
            local result_status sub_id
            result_status="$(/usr/bin/python3 -c 'import json,sys; d=json.loads(sys.argv[1]); print(d.get("status",""))' "$out" 2>/dev/null || true)"
            sub_id="$(/usr/bin/python3 -c 'import json,sys; d=json.loads(sys.argv[1]); print(d.get("id",""))' "$out" 2>/dev/null || true)"
            if [[ "$result_status" == "Accepted" ]]; then
                echo "Notarized $(basename "$path") (submission $sub_id)"
                return 0
            fi
            echo "Notarization rejected for $(basename "$path") (status=$result_status, id=$sub_id):" >&2
            if [[ -n "$sub_id" ]]; then
                xcrun notarytool log "$sub_id" --keychain-profile "$NOTARY_PROFILE" >&2 || true
            else
                echo "$out" >&2
            fi
            exit 1
        fi
        if grep -Eiq "abortedUpload|deadlineExceeded|timed out|connection reset|NSURLErrorDomain" <<<"$out" && [[ "$attempt" -lt 4 ]]; then
            echo "Transient notarytool upload error on attempt $attempt; retrying…" >&2
            attempt=$((attempt + 1))
            if [[ "$attempt" -ge 2 ]]; then no_s3=1; fi
            sleep $((attempt * 15))
            continue
        fi
        echo "notarytool failed for $path (exit $status):" >&2
        echo "$out" >&2
        exit 1
    done
}

staple() {
    local path="$1"
    local backup="$STAGE/$(basename "$path").unstapled"
    rm -rf "$backup"
    /usr/bin/ditto "$path" "$backup"
    local attempt=1
    while true; do
        if [[ "$attempt" -gt 1 ]]; then
            rm -rf "$path"
            /usr/bin/ditto "$backup" "$path"
        fi
        local out status=0
        out="$(xcrun stapler staple -v "$path" 2>&1)" || status=$?
        if [[ "$status" -eq 0 ]]; then
            rm -rf "$backup"
            xcrun stapler validate "$path"
            return 0
        fi
        if { [[ "$status" -eq 65 && "$out" == *"Record not found"* ]] || [[ "$status" -eq 73 ]]; } && [[ "$attempt" -lt 6 ]]; then
            echo "Stapler ticket not yet published (attempt $attempt); waiting 20s…" >&2
            attempt=$((attempt + 1))
            sleep 20
            continue
        fi
        echo "$out" >&2
        echo "stapler failed for $path (exit $status)" >&2
        exit 1
    done
}

NOTARY_ZIP="$STAGE/notarization.zip"
/usr/bin/ditto -c -k --keepParent "$APP" "$NOTARY_ZIP"
notarize "$NOTARY_ZIP"
staple "$APP"
/usr/bin/codesign --verify --deep --strict "$APP"
/usr/sbin/spctl --assess --type execute --verbose=2 "$APP"

FINAL_ZIP="$STAGE/${APP_NAME}-${APP_VERSION}-arm64.zip"
echo "==> Packaging stapled ZIP archive…"
/usr/bin/ditto -c -k --keepParent "$APP" "$FINAL_ZIP"

DMG_ROOT="$STAGE/dmg-root"
mkdir -p "$DMG_ROOT"
/usr/bin/ditto "$APP" "$DMG_ROOT/$APP_NAME.app"
ln -s /Applications "$DMG_ROOT/Applications"

FINAL_DMG="$STAGE/${APP_NAME}-${APP_VERSION}-arm64.dmg"
echo "==> Creating compressed disk image…"
for attempt in 1 2 3; do
    if /usr/bin/hdiutil create -volname "$APP_NAME" -srcfolder "$DMG_ROOT" -format UDZO -ov "$FINAL_DMG"; then
        break
    fi
    if [[ "$attempt" -eq 3 ]]; then exit 1; fi
    rm -f "$FINAL_DMG"
    sleep 3
done

echo "==> Signing, notarizing, and stapling DMG…"
/usr/bin/codesign --force --sign "$IDENTITY" --timestamp "$FINAL_DMG"
notarize "$FINAL_DMG"
staple "$FINAL_DMG"
/usr/sbin/spctl --assess --type open --context context:primary-signature --verbose=2 "$FINAL_DMG"

mkdir -p "$OUT_DIR"
rm -rf "$OUT_DIR/$APP_NAME.app" \
       "$OUT_DIR/${APP_NAME}-${APP_VERSION}-arm64.dmg" \
       "$OUT_DIR/${APP_NAME}-${APP_VERSION}-arm64.zip" \
       "$OUT_DIR/SHA256SUMS.txt"
mv "$APP" "$FINAL_DMG" "$FINAL_ZIP" "$OUT_DIR/"
(
    cd "$OUT_DIR"
    /usr/bin/shasum -a 256 "${APP_NAME}-${APP_VERSION}-arm64.dmg" "${APP_NAME}-${APP_VERSION}-arm64.zip" > SHA256SUMS.txt
)

echo "==> Release artifacts ready in $OUT_DIR:"
ls -lh "$OUT_DIR/${APP_NAME}-${APP_VERSION}-arm64.dmg" "$OUT_DIR/${APP_NAME}-${APP_VERSION}-arm64.zip"
cat "$OUT_DIR/SHA256SUMS.txt"
