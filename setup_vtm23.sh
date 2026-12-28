#!/usr/bin/env bash
# =============================================================================
# Tu dong clone va build VVCSoftware_VTM (tag VTM-23.0) o che do Release tren Linux (Ubuntu/Debian).
# Cach dung:
#   bash setup_vtm23.sh
#   bash setup_vtm23.sh /data/VVCSoftware_VTM VTM-23.0
# =============================================================================
set -euo pipefail

TARGET_DIR="${1:-$HOME/VVCSoftware_VTM}"
TAG="${2:-VTM-23.0}"
REPO_URL="https://vcgit.hhi.fraunhofer.de/jvet/VVCSoftware_VTM.git"
JOBS="$(nproc 2>/dev/null || echo 4)"

require_cmd() {
    if ! command -v "$1" >/dev/null 2>&1; then
        echo "[ERR] Khong tim thay '$1'. Cai tren Ubuntu bang:" >&2
        echo "      sudo apt-get update && sudo apt-get install -y build-essential cmake git" >&2
        exit 1
    fi
}

echo "=== [1/5] Kiem tra git, cmake, g++ ==="
require_cmd git
require_cmd cmake
require_cmd g++
git --version
cmake --version | awk 'NR==1'
g++ --version | awk 'NR==1'

echo "=== [2/5] Clone / Cap nhat repository VVCSoftware_VTM ==="
if [ ! -d "$TARGET_DIR/.git" ]; then
    git clone "$REPO_URL" "$TARGET_DIR"
else
    echo "Thu muc da ton tai: $TARGET_DIR"
fi

echo "=== [3/5] Checkout dung tag $TAG va ghi commit hash ==="
git -C "$TARGET_DIR" fetch --tags --force
git -C "$TARGET_DIR" checkout "$TAG"

COMMIT_HASH="$(git -C "$TARGET_DIR" rev-parse HEAD)"
DESCRIBE="$(git -C "$TARGET_DIR" describe --tags --always)"
TIMESTAMP="$(date -Iseconds)"

VERSION_FILE="$TARGET_DIR/vtm_version_info.txt"
cat > "$VERSION_FILE" <<EOF
Repository: $REPO_URL
Requested Tag: $TAG
Describe: $DESCRIBE
Commit Hash: $COMMIT_HASH
Build Config: Release (Linux $(uname -m))
Recorded At: $TIMESTAMP
EOF
echo "Da ghi thong tin phien ban vao: $VERSION_FILE"
cat "$VERSION_FILE"

echo "=== [4/5] Cau hinh va build VTM Release (-j$JOBS) ==="
BUILD_DIR="$TARGET_DIR/build"
cmake -S "$TARGET_DIR" -B "$BUILD_DIR" -DCMAKE_BUILD_TYPE=Release
cmake --build "$BUILD_DIR" --parallel "$JOBS"

echo "=== [5/5] Tim va kiem tra EncoderAppStatic / DecoderAppStatic ==="
ENCODER_BIN="$(find "$TARGET_DIR/bin" -type f \( -name "EncoderAppStatic" -o -name "EncoderApp" \) -executable 2>/dev/null | sort | awk 'NR==1' || true)"
DECODER_BIN="$(find "$TARGET_DIR/bin" -type f \( -name "DecoderAppStatic" -o -name "DecoderApp" \) -executable 2>/dev/null | sort | awk 'NR==1' || true)"

if [ -z "$ENCODER_BIN" ]; then
    echo "[ERR] Khong tim thay EncoderAppStatic trong $TARGET_DIR/bin" >&2
    exit 1
fi

echo "EncoderApp: $ENCODER_BIN"
if [ -n "$DECODER_BIN" ]; then
    echo "DecoderApp: $DECODER_BIN"
else
    echo "[INFO] Khong tim thay DecoderApp (tuy chon neu use_decoder_app: false)."
fi

echo "Kiem tra EncoderApp --help (10 dong dau):"
("$ENCODER_BIN" --help 2>&1 || true) | awk 'NR<=10'

echo ""
echo "HOAN TAT BUILD $TAG! Cap nhat vtm_dir trong config_linux.yaml thanh: $TARGET_DIR"
