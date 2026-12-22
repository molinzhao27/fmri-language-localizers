#!/usr/bin/env bash
# Build, sign, and atomically stage or install the macOS fMRIPipeline.app bundle.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PIPELINE_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
APP_PKG_DIR="${PIPELINE_DIR}/app"
ENGINE_SRC_DIR="${PIPELINE_DIR}/engine"
DIST_DIR="${PIPELINE_DIR}/dist"
APP_NAME="fMRIPipeline"
BUNDLE_ID="com.molinzhao.fmri-pipeline"
INSTALL=false

case "${1:-}" in
    "") ;;
    --install) INSTALL=true ;;
    -h|--help) echo "Usage: $0 [--install]"; exit 0 ;;
    *) echo "Usage: $0 [--install]" >&2; exit 2 ;;
esac
if (( $# > 1 )); then echo "Usage: $0 [--install]" >&2; exit 2; fi

PYTHON="${PIPELINE_DIR}/.venv/bin/python"
if [[ ! -x "$PYTHON" ]]; then
    echo "Error: ${PYTHON} not found. Run scripts/setup_venv.sh first." >&2
    exit 1
fi
export PYTHONPYCACHEPREFIX="$HOME/Library/Caches/fMRIPipeline/pycache"
"$PYTHON" -c 'import sys; raise SystemExit(0 if sys.version_info >= (3, 12) else 1)'

if [[ ! -f "${ENGINE_SRC_DIR}/worker.py" ]]; then
    echo "Error: engine worker not found at ${ENGINE_SRC_DIR}/worker.py" >&2
    exit 1
fi

# Stage inside the destination directory so the final swap stays on one filesystem.
DEST_DIR="$DIST_DIR"
if [[ "$INSTALL" == true ]]; then DEST_DIR="/Applications"; fi
mkdir -p "$DEST_DIR"
DEST="$DEST_DIR/$APP_NAME.app"
STAGE="$(mktemp -d "$DEST_DIR/.$APP_NAME.XXXXXXXX")"
APP_BUNDLE="$STAGE/$APP_NAME.app"

cleanup() {
    local rc=$?
    trap - EXIT INT TERM
    if [[ -d "$STAGE/previous" && ! -e "$DEST" && ! -L "$DEST" ]]; then
        mv "$STAGE/previous" "$DEST" || true
    fi
    rm -rf "$STAGE" || true
    exit "$rc"
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

echo "Building ${APP_NAME} (release)..."
cd "${APP_PKG_DIR}"
swift build -c release

BIN_DIR="$(swift build -c release --show-bin-path)"
BIN_PATH="${BIN_DIR}/${APP_NAME}"
if [[ ! -x "${BIN_PATH}" ]]; then
    echo "Error: compiled binary not found at ${BIN_PATH}" >&2
    exit 1
fi

echo "Packaging ${DEST}..."
mkdir -p "${APP_BUNDLE}/Contents/MacOS"
mkdir -p "${APP_BUNDLE}/Contents/Resources/engine"

cp "${BIN_PATH}" "${APP_BUNDLE}/Contents/MacOS/${APP_NAME}"
chmod +x "${APP_BUNDLE}/Contents/MacOS/${APP_NAME}"

rsync -a --exclude '__pycache__' --exclude '*.pyc' --exclude '.DS_Store' \
    "${ENGINE_SRC_DIR}/" "${APP_BUNDLE}/Contents/Resources/engine/"
# The engine syncs results to this Mac with the same script the relay uses.
cp -p "${PIPELINE_DIR}/../code/sync_from_pc.sh" "${APP_BUNDLE}/Contents/Resources/engine/"

cat > "${APP_BUNDLE}/Contents/Info.plist" << 'EOF'
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
    <key>CFBundleDevelopmentRegion</key>
    <string>en</string>
    <key>CFBundleDisplayName</key>
    <string>fMRIPipeline</string>
    <key>CFBundleExecutable</key>
    <string>fMRIPipeline</string>
    <key>CFBundleIdentifier</key>
    <string>com.molinzhao.fmri-pipeline</string>
    <key>CFBundleInfoDictionaryVersion</key>
    <string>6.0</string>
    <key>CFBundleName</key>
    <string>fMRIPipeline</string>
    <key>CFBundlePackageType</key>
    <string>APPL</string>
    <key>CFBundleShortVersionString</key>
    <string>1.0.0</string>
    <key>CFBundleVersion</key>
    <string>1</string>
    <key>LSMinimumSystemVersion</key>
    <string>14.0</string>
    <key>NSHighResolutionCapable</key>
    <true/>
    <key>NSPrincipalClass</key>
    <string>NSApplication</string>
</dict>
</plist>
EOF

# Embed the venv Python path and git commit (when available) into Info.plist, then ad-hoc sign.
plutil -insert FMRIPipelinePythonPath -string "$PYTHON" "$APP_BUNDLE/Contents/Info.plist"
GIT_SHA="$(git -C "$PIPELINE_DIR" rev-parse --short HEAD 2>/dev/null || true)"
if [[ -n "$GIT_SHA" ]]; then
    plutil -replace CFBundleVersion -string "1.${GIT_SHA}" "$APP_BUNDLE/Contents/Info.plist"
    plutil -insert FMRIPipelineGitCommit -string "$GIT_SHA" "$APP_BUNDLE/Contents/Info.plist"
fi
plutil -lint "$APP_BUNDLE/Contents/Info.plist"

codesign --force --sign - "$APP_BUNDLE"
codesign --verify --strict --verbose=2 "$APP_BUNDLE"

# Atomically swap into destination; restore previous bundle if verification fails.
if [[ -e "$DEST" || -L "$DEST" ]]; then
    identifier="$(plutil -extract CFBundleIdentifier raw "$DEST/Contents/Info.plist" 2>/dev/null || true)"
    if [[ -L "$DEST" || ! -d "$DEST" || "$identifier" != "$BUNDLE_ID" ]]; then
        echo "Refusing to replace unexpected path $DEST" >&2
        exit 1
    fi
    mv "$DEST" "$STAGE/previous"
fi
mv "$APP_BUNDLE" "$DEST"
if ! codesign --verify --strict "$DEST"; then
    mv "$DEST" "$APP_BUNDLE"
    exit 1
fi

if [[ "$INSTALL" == true ]]; then
    if [[ -d "$DIST_DIR/$APP_NAME.app" && ! -L "$DIST_DIR/$APP_NAME.app" ]]; then
        old_id="$(plutil -extract CFBundleIdentifier raw "$DIST_DIR/$APP_NAME.app/Contents/Info.plist" 2>/dev/null || true)"
        if [[ "$old_id" == "$BUNDLE_ID" ]]; then
            rm -rf "$DIST_DIR/$APP_NAME.app"
        fi
    fi
    echo "Installed $DEST"
else
    echo "Built $DEST"
fi
