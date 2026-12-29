#!/usr/bin/env bash
# =============================================================================
# Dong goi ket qua Pha 1 (--encode-only) thanh 1 file .tar.gz nhe de dua len
# Kaggle GPU chay Pha 2 (kaggle_phase2_eval.ipynb --eval-only).
#
# Cach dung (tren may lab Ubuntu):
#   bash pack_phase1_for_kaggle.sh
#   bash pack_phase1_for_kaggle.sh [OUT_TAR_GZ] [RESULTS_DIR] [ANN_ZIP] [DECODER_BIN]
#
# Meo ghep nhieu may CPU (VD: PC1=RA, PC2=LD, PC3=AI) truoc khi dong goi:
#   mkdir -p /work/com6/merged_results/bitstreams
#   cp -rn pc1/bitstreams/* pc2/bitstreams/* pc3/bitstreams/* /work/com6/merged_results/bitstreams/
#   head -n 1 pc1/encode_manifest.csv > /work/com6/merged_results/encode_manifest.csv
#   tail -n +2 -q pc1/encode_manifest.csv pc2/encode_manifest.csv pc3/encode_manifest.csv >> /work/com6/merged_results/encode_manifest.csv
#   bash pack_phase1_for_kaggle.sh /work/com6/vtm_phase1_merged.tar.gz /work/com6/merged_results
# =============================================================================
set -euo pipefail

OUT_TAR_GZ="${1:-/work/com6/vtm_phase1_bundle.tar.gz}"
RESULTS_DIR="${2:-/work/com6/vtm_vcm_results}"
ANN_ZIP="${3:-/work/com6/datasets/SFU-HW-Objects-v1.zip}"
DECODER_BIN="${4:-/work/com6/VVCSoftware_VTM/bin/umake/gcc-11.4/x86_64/release/DecoderApp}"

MANIFEST="${RESULTS_DIR}/encode_manifest.csv"
BITSTREAMS_DIR="${RESULTS_DIR}/bitstreams"

if [ ! -s "${MANIFEST}" ]; then
    echo "[ERR] Khong tim thay hoac rong: ${MANIFEST}" >&2
    exit 1
fi

if [ ! -d "${BITSTREAMS_DIR}" ]; then
    echo "[ERR] Khong tim thay thu muc bitstreams: ${BITSTREAMS_DIR}" >&2
    exit 1
fi

# Dem so file .bin va thong ke nhanh manifest
BIN_COUNT="$(find "${BITSTREAMS_DIR}" -type f -name '*.bin' | wc -l)"
MANIFEST_ROWS="$(awk 'NR>1 && NF>0 {c++} END{print c+0}' "${MANIFEST}")"

echo "=== KIEM TRA NGUON PHA 1 ==="
echo "  RESULTS_DIR   : ${RESULTS_DIR}"
echo "  Manifest rows : ${MANIFEST_ROWS}"
echo "  Bitstream .bin: ${BIN_COUNT}"

if [ "${BIN_COUNT}" -eq 0 ]; then
    echo "[ERR] Khong co file .bin nao trong ${BITSTREAMS_DIR}!" >&2
    exit 1
fi

python3 - "${MANIFEST}" <<'PY'
import csv, sys
from collections import Counter

path = sys.argv[1]
modes, seqs = Counter(), Counter()
with open(path, "r", encoding="utf-8-sig", newline="") as fh:
    for row in csv.DictReader(fh):
        modes[row.get("Config", "?")] += 1
        seqs[row.get("Sequence", "?")] += 1
print("  Che do (modes):", dict(sorted(modes.items())))
print(f"  So chuoi video: {len(seqs)} -> {', '.join(sorted(seqs.keys()))}")
PY

# Tao thu muc staging tam (dung symlink + tar -h de khong nhan doi dung luong)
OUT_DIR="$(dirname "${OUT_TAR_GZ}")"
mkdir -p "${OUT_DIR}"
STAGE_DIR="$(mktemp -d "${OUT_DIR}/.pack_vtm_stage_XXXXXX")"
trap 'rm -rf "${STAGE_DIR}"' EXIT

ln -s "${MANIFEST}" "${STAGE_DIR}/encode_manifest.csv"
ln -s "${BITSTREAMS_DIR}" "${STAGE_DIR}/bitstreams"

if [ -f "${RESULTS_DIR}/run_metadata.json" ]; then
    ln -s "${RESULTS_DIR}/run_metadata.json" "${STAGE_DIR}/run_metadata.json"
    echo "  Metadata      : CO (run_metadata.json)"
fi

if [ -f "${ANN_ZIP}" ]; then
    ln -s "${ANN_ZIP}" "${STAGE_DIR}/SFU-HW-Objects-v1.zip"
    echo "  Annotations   : CO (${ANN_ZIP})"
else
    echo "  [WARN] Khong thay ${ANN_ZIP} — nho dinh kem nhan rieng tren Kaggle Input!" >&2
fi

if [ -x "${DECODER_BIN}" ]; then
    mkdir -p "${STAGE_DIR}/bin"
    ln -s "${DECODER_BIN}" "${STAGE_DIR}/bin/DecoderApp"
    echo "  DecoderApp    : CO (${DECODER_BIN})"
else
    echo "  [WARN] Khong thay DecoderApp tai ${DECODER_BIN} — notebook Kaggle se tu build." >&2
fi

echo "=== DANG NEN: ${OUT_TAR_GZ} ==="
TMP_OUT="${OUT_TAR_GZ}.tmp"
rm -f "${TMP_OUT}"
tar -chzf "${TMP_OUT}" -C "${STAGE_DIR}" .
mv -f "${TMP_OUT}" "${OUT_TAR_GZ}"

echo "=== XAC MINH FILE NEN ==="
tar -tzf "${OUT_TAR_GZ}" >/dev/null
ARCHIVE_BIN_COUNT="$(tar -tzf "${OUT_TAR_GZ}" | grep -cE '\.bin$' || true)"
OUT_SIZE="$(du -sh "${OUT_TAR_GZ}" | awk '{print $1}')"

echo "[OK] Dong goi thanh cong!"
echo "  File dau ra   : ${OUT_TAR_GZ} (${OUT_SIZE})"
echo "  .bin trong goi: ${ARCHIVE_BIN_COUNT} (goc: ${BIN_COUNT})"
echo "  Dong manifest : ${MANIFEST_ROWS}"
echo ""
echo "Buoc tiep theo: Upload file nay len Kaggle (Add Input -> Upload Dataset)"
echo "roi mo kaggle_phase2_eval.ipynb (GPU T4 x2 hoac P100) va bam Run All!"
