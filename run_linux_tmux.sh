#!/usr/bin/env bash
# =============================================================================
# Chay nen VTM-23.0 VCM Benchmark trong phien tmux (khong bi tat khi ngat SSH).
# Cach dung:
#   bash run_linux_tmux.sh RA 8
#   bash run_linux_tmux.sh AI 8
#   bash run_linux_tmux.sh LD 8
#   bash run_linux_tmux.sh all 8
# Xem lai log bat cu luc nao:
#   tmux attach -t vtm_vcm_RA
#   (Thoat ra ma KHONG tat chuong trinh: bam Ctrl+B roi bam D)
# =============================================================================
set -euo pipefail

MODE="${1:-RA}"
WORKERS="${2:-8}"
CONFIG="${3:-config_linux.yaml}"
shift 3 2>/dev/null || true
EXTRA_ARGS="$*"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SESSION="vtm_vcm_${MODE}"
LOG_FILE="${SCRIPT_DIR}/run_${MODE}.log"

if [ -x "${SCRIPT_DIR}/.venv/bin/python" ]; then
    PYTHON_BIN="${SCRIPT_DIR}/.venv/bin/python"
else
    PYTHON_BIN="$(command -v python3)"
fi

CMD="cd '${SCRIPT_DIR}' && '${PYTHON_BIN}' -u run_benchmark.py --config '${CONFIG}' --mode '${MODE}' --workers '${WORKERS}' ${EXTRA_ARGS} 2>&1 | tee -a '${LOG_FILE}'"

if command -v tmux >/dev/null 2>&1; then
    if tmux has-session -t "$SESSION" 2>/dev/null; then
        echo "[INFO] Phien tmux '$SESSION' dang chay roi. Ket noi lai bang:"
        echo "       tmux attach -t $SESSION"
        exit 0
    fi
    tmux new-session -d -s "$SESSION" "bash -lc \"$CMD\""
    echo "[OK] Da khoi chay nen trong tmux session: $SESSION"
    echo "     - Xem tien do : tmux attach -t $SESSION   (thoat tam: Ctrl+B roi D)"
    echo "     - Xem log truc tiep: tail -f $LOG_FILE"
else
    echo "[WARN] Chua cai tmux -> dung nohup chay nen (khuyen nghi: sudo apt-get install -y tmux)."
    nohup bash -lc "$CMD" >/dev/null 2>&1 &
    echo "[OK] Da khoi chay nen (PID=$!). Theo doi log bang: tail -f $LOG_FILE"
fi
