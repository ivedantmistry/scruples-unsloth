#!/bin/zsh
# ---------------------------------------------------------------------------
# FULL RUN - BINARY-RUN (self-healing wrapper: up to 3 auto-retries)
# Executes aita_binary_experiment.ipynb in place. The notebook itself resumes:
#   - BERT grid: configs with a row in results/grid_search_partial.csv AND a
#     results/bert_ckpt_<X>/ checkpoint are skipped (config A -> skipped)
#   - later sections are deterministic and safe to re-run after a kill
# Each attempt: caffeinate -i (no idle sleep), per-cell timeout disabled
# (training cells legitimately run for hours).
# ---------------------------------------------------------------------------
set -u
cd /Users/vedantmistry/Desktop/scruples-unsloth

LOG=run_binary.log
MAX_ATTEMPTS=3
RC=1

# --- memory watchdog: append RAM/swap pressure to the log every 60s so a
# --- jetsam kill (if it happens) leaves forensic evidence behind ---
watchdog() {
    while true; do
        echo "[watchdog $(date '+%H:%M:%S')] $(memory_pressure | grep 'System-wide' | sed 's/^ *//') | swap: $(sysctl -n vm.swapusage)" >> "$LOG"
        sleep 60
    done
}
watchdog &
WATCHDOG_PID=$!
trap 'kill $WATCHDOG_PID 2>/dev/null' EXIT

for i in $(seq 1 $MAX_ATTEMPTS); do
    echo "=== BINARY-RUN.${i} STARTED  $(date '+%Y-%m-%d %H:%M:%S') ===" | tee -a "$LOG"
    caffeinate -i .venv/bin/jupyter nbconvert \
        --to notebook --execute --inplace \
        --ExecutePreprocessor.timeout=-1 \
        --ExecutePreprocessor.kernel_name=python3 \
        aita_binary_experiment.ipynb >> "$LOG" 2>&1
    RC=$?
    echo "=== BINARY-RUN.${i} EXITED rc=${RC}  $(date '+%Y-%m-%d %H:%M:%S') ===" | tee -a "$LOG"
    if [ "$RC" -eq 0 ]; then
        echo "=== FULL RUN COMPLETE ===" | tee -a "$LOG"
        exit 0
    fi
    # brief cooldown before retrying (let the system settle after a kill)
    sleep 30
done

echo "=== ALL ${MAX_ATTEMPTS} RETRIES EXHAUSTED (last rc=${RC}) ===" | tee -a "$LOG"
exit "$RC"
