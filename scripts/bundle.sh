#!/usr/bin/env bash
# Build FaceShift.app: SwiftUI front end linked directly to Rust libfaceshift_engine.dylib (ONNX Runtime + CoreML).
#
#   scripts/bundle.sh debug   -> build/FaceShift.app (debug build)
#   scripts/bundle.sh release -> build/FaceShift.app + build/FaceShift-<version>-macos.zip (with INSTALL.txt)
set -euo pipefail

MODE="${1:-release}"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
OUT="$ROOT/build"
APP="$OUT/FaceShift.app"
VERSION="$(sed -n 's/^version *= *"\(.*\)"/\1/p' "$ROOT/Cargo.toml" | head -1)"

CARGO_FLAGS=""
SWIFT_FLAGS="-c debug"
RUST_DIR="$ROOT/target/debug"
if [[ "$MODE" == "release" ]]; then
  CARGO_FLAGS="--release"
  SWIFT_FLAGS="-c release"
  RUST_DIR="$ROOT/target/release"
fi

echo "==> Building Rust engine ($MODE)"
# shellcheck disable=SC2086
cargo build --manifest-path "$ROOT/Cargo.toml" $CARGO_FLAGS

echo "==> Staging libfaceshift_engine.dylib"
mkdir -p "$ROOT/target/ffi"
cp "$RUST_DIR/libfaceshift_engine.dylib" "$ROOT/target/ffi/libfaceshift_engine.dylib"
install_name_tool -id @rpath/libfaceshift_engine.dylib "$ROOT/target/ffi/libfaceshift_engine.dylib"

echo "==> Building Swift app ($MODE)"
# shellcheck disable=SC2086
swift build $SWIFT_FLAGS --package-path "$ROOT/app"
# shellcheck disable=SC2086
SWIFT_BIN="$(swift build $SWIFT_FLAGS --package-path "$ROOT/app" --show-bin-path)"

echo "==> Assembling $APP"
rm -rf "$APP"
mkdir -p "$APP/Contents/MacOS" "$APP/Contents/Frameworks" "$APP/Contents/Resources"
cp "$SWIFT_BIN/FaceShift" "$APP/Contents/MacOS/FaceShift"
cp "$RUST_DIR/faceshift-cli" "$APP/Contents/MacOS/faceshift-cli"
cp "$ROOT/target/ffi/libfaceshift_engine.dylib" "$APP/Contents/Frameworks/libfaceshift_engine.dylib"
sed "s/__VERSION__/$VERSION/g" "$ROOT/app/Resources/Info.plist" > "$APP/Contents/Info.plist"
printf 'APPL????' > "$APP/Contents/PkgInfo"

echo "==> Generating AppIcon.icns"
WORK="$(mktemp -d)"
trap 'rm -rf "$WORK"' EXIT
ICONSET="$WORK/AppIcon.iconset"
mkdir -p "$ICONSET"
if command -v rsvg-convert >/dev/null 2>&1; then
  rsvg-convert -w 1024 -h 1024 "$ROOT/assets/icon.svg" -o "$WORK/icon_1024.png"
  ICON_SRC="$WORK/icon_1024.png"
else
  qlmanage -t -s 1024 -o "$WORK" "$ROOT/assets/icon.svg" >/dev/null 2>&1
  ICON_SRC="$WORK/icon.svg.png"
fi
if [[ -f "$ICON_SRC" ]]; then
  for pt in 16 32 128 256 512; do
    sips -z "$pt" "$pt" "$ICON_SRC" --out "$ICONSET/icon_${pt}x${pt}.png" >/dev/null
    d=$((pt * 2))
    sips -z "$d" "$d" "$ICON_SRC" --out "$ICONSET/icon_${pt}x${pt}@2x.png" >/dev/null
  done
  iconutil -c icns "$ICONSET" -o "$APP/Contents/Resources/AppIcon.icns"
fi

echo "==> Stripping dev rpath from bundled FaceShift binary"
install_name_tool -delete_rpath "$ROOT/target/ffi" "$APP/Contents/MacOS/FaceShift" 2>/dev/null || true

echo "==> Signing (ad hoc)"
codesign --force --sign - "$APP/Contents/Frameworks/libfaceshift_engine.dylib"
codesign --force --sign - "$APP/Contents/MacOS/faceshift-cli"
codesign --force --sign - "$APP/Contents/MacOS/FaceShift"
codesign --force --sign - "$APP"

if [[ "$MODE" == "release" ]]; then
  echo "==> Packaging release zip"
  DIST="$ROOT/build/dist"
  ZIP="$ROOT/build/FaceShift-$VERSION-macos.zip"
  rm -rf "$DIST" "$ZIP"
  mkdir -p "$DIST"
  ditto "$APP" "$DIST/FaceShift.app"
  cp "$ROOT/INSTALL.txt" "$DIST/INSTALL.txt"
  ditto -c -k "$DIST" "$ZIP"
  echo "==> Archive: $ZIP"
fi

echo "==> Done: $APP ($VERSION)"
