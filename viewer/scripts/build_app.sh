#!/usr/bin/env bash
# Build, sign, and atomically stage or install the macOS fMRIViewer.app bundle.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VIEWER_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
APP_PKG_DIR="${VIEWER_DIR}/app"
DERIVATIVES="$(dirname "$VIEWER_DIR")/derivatives"
ENGINE_SRC_DIR="${VIEWER_DIR}/engine"
DIST_DIR="${VIEWER_DIR}/dist"
APP_NAME="fMRIViewer"
INSTALL=false
case "${1:-}" in
    "") ;;
    --install) INSTALL=true ;;
    -h|--help) echo "Usage: $0 [--install]"; exit 0 ;;
    *) echo "Usage: $0 [--install]" >&2; exit 2 ;;
esac
if (( $# > 1 )); then echo "Usage: $0 [--install]" >&2; exit 2; fi

PYTHON="${VIEWER_DIR}/.venv/bin/python"
if [[ ! -x "$PYTHON" ]]; then
    echo "Error: run scripts/setup_venv.sh." >&2
    exit 1
fi
# Keep .venv/bin/python as invoked, even when it is a symlink to the system interpreter.
export PYTHONPYCACHEPREFIX="$HOME/Library/Caches/fMRIViewer/pycache"
"$PYTHON" -c 'import nibabel, numpy, scipy, PIL'
if [[ ! -f "/Library/Application Support/Rogue Research/Brainsight/ProjectTemplates/MNIICBM152-v21.bsproj" ]]; then
    echo "Brainsight 2.6b template missing (MNIICBM152-v21.bsproj). Only image exports are available." >&2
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

test -f "$ENGINE_SRC_DIR/brainsight_surface.py"
rsync -a --exclude '__pycache__' --exclude '*.pyc' --exclude '.DS_Store' \
        --exclude 'Brainsight.command' \
        "${ENGINE_SRC_DIR}/" "${APP_BUNDLE}/Contents/Resources/engine/"

cat > "${APP_BUNDLE}/Contents/Info.plist" << 'EOF'
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
    <key>CFBundleDevelopmentRegion</key>
    <string>en</string>
    <key>CFBundleDisplayName</key>
    <string>fMRIViewer</string>
    <key>CFBundleExecutable</key>
    <string>fMRIViewer</string>
    <key>CFBundleIdentifier</key>
    <string>com.molinzhao.fmri-viewer</string>
    <key>CFBundleInfoDictionaryVersion</key>
    <string>6.0</string>
    <key>CFBundleName</key>
    <string>fMRIViewer</string>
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

# Embed the local derivatives path, venv Python, and git commit (when available) into Info.plist, then ad-hoc sign.
plutil -insert FMRIViewerDefaultDerivatives -string "$DERIVATIVES" "$APP_BUNDLE/Contents/Info.plist"
plutil -insert FMRIViewerPythonPath -string "$PYTHON" "$APP_BUNDLE/Contents/Info.plist"
GIT_SHA="$(git -C "$VIEWER_DIR" rev-parse --short HEAD 2>/dev/null || true)"
if [[ -n "$GIT_SHA" ]]; then
    plutil -replace CFBundleVersion -string "1.${GIT_SHA}" "$APP_BUNDLE/Contents/Info.plist"
    plutil -insert FMRIViewerGitCommit -string "$GIT_SHA" "$APP_BUNDLE/Contents/Info.plist"
fi
plutil -lint "$APP_BUNDLE/Contents/Info.plist"
codesign --force --sign - "$APP_BUNDLE"
codesign --verify --strict --verbose=2 "$APP_BUNDLE"

# Stage on the destination volume. Keep the previous installation until the
# signed replacement is ready and restore it if the rename fails.
if [[ -e "$DEST" || -L "$DEST" ]]; then
    identifier="$(plutil -extract CFBundleIdentifier raw "$DEST/Contents/Info.plist" 2>/dev/null || true)"
    if [[ -L "$DEST" || ! -d "$DEST" || "$identifier" != com.molinzhao.fmri-viewer ]]; then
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
    # Discard only previous builds of this viewer, never an unrelated bundle.
    for old in "$DIST_DIR/$APP_NAME.app" "$DIST_DIR/BrainsightTMS.app" "/Applications/BrainsightTMS.app"; do
        if [[ -d "$old" && ! -L "$old" ]]; then
            identifier="$(plutil -extract CFBundleIdentifier raw "$old/Contents/Info.plist" 2>/dev/null || true)"
            case "$identifier" in
                com.molinzhao.fmri-viewer|com.molinzhao.brainsight-tms) rm -rf "$old" ;;
            esac
        fi
    done
    echo "Installed $DEST"
else
    echo "Built $DEST"
fi
