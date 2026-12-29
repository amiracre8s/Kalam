#!/usr/bin/env bash
# Makes the "tinyasr" folder: Telegram's TinyASR (Apache-2.0), the library for this Mac and its
# models, about 95 MB. Skipped when it is already there for the same version and patch.
# Needs Rust (https://rustup.rs); GitHub's build machines have it.
set -euo pipefail
cd "$(dirname "$0")/.."
REV=c2e03f26442ab2e4b9e14c3919a85eede2f86d84
WANT="$REV $(shasum -a 256 tools/tinyasr.patch | cut -c1-16)"
[ "$(cat tinyasr/VERSION 2>/dev/null || true)" = "$WANT" ] && { echo "TinyASR is ready."; exit 0; }
command -v cargo >/dev/null || { echo "Install Rust first: https://rustup.rs"; exit 1; }

SRC="$(mktemp -d)"
trap 'rm -rf "$SRC"' EXIT
git clone -q https://github.com/dkaraush/tinyasr.git "$SRC"
git -C "$SRC" checkout -q "$REV"
git -C "$SRC" apply "$PWD/tools/tinyasr.patch"      # adds tinyasr_file_score and tinyasr_file_set_phrases
(cd "$SRC" && MACOSX_DEPLOYMENT_TARGET=13.0 cargo rustc -q --release --lib --features c-api \
    --target aarch64-apple-darwin --crate-type cdylib)
mkdir -p tinyasr
cp "$SRC/target/aarch64-apple-darwin/release/libtinyasr.dylib" tinyasr/
install_name_tool -id @rpath/libtinyasr.dylib tinyasr/libtinyasr.dylib
codesign --force -s - tinyasr/libtinyasr.dylib
for m in ar.tzf en-es-it-pt.tzf tinylid.bin silero_vad.onnx; do gunzip -c "$SRC/models/$m.gz" > "tinyasr/$m"; done
cp "$SRC/LICENSE" tinyasr/TinyASR-LICENSE.txt
cp tools/tinyasr-notice.txt tinyasr/NOTICE.txt
echo "$WANT" > tinyasr/VERSION
echo "TinyASR is ready: tinyasr/"
