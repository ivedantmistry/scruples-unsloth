#!/bin/zsh
# ---------------------------------------------------------------------------
# SURVIVAL SUPERVISOR for the full run (binary Experiment B)
# Background: 4 of 5 attempts were killed by an unlogged "ghost" that takes
# out the WHOLE process group of the launch (this even killed the retry
# wrapper itself at 16:05 on Dec 28). This supervisor:
#   - lives OUTSIDE the wrapper's process group (proven-survivor pattern:
#     later-launched processes survived every ghost event)
#   - starts each wrapper run in its OWN session via os.setsid(), so a
#     pgid-targeted kill cannot reach the supervisor
#   - relaunches the wrapper (fresh 3 internal retries each time) if it dies
#     before the run completes, up to MAX_RESTARTS wrapper lifetimes
#   - exits cleanly when the completion marker appears in the log
# The notebook itself resumes: grid rows skip completed BERT configs.
# ---------------------------------------------------------------------------
LOG=run_binary.log
SLOG=supervisor_binary.log
MARKER="FULL RUN COMPLETE"
MAX_RESTARTS=5
restarts=0

note() { echo "[supervisor $(date '+%Y-%m-%d %H:%M:%S')] $1" >> "$SLOG"; }

while [ "$restarts" -lt "$MAX_RESTARTS" ]; do
    if grep -q "$MARKER" "$LOG" 2>/dev/null; then
        note "run complete - supervisor exiting"; exit 0
    fi
    restarts=$((restarts + 1))
    note "launching wrapper (supervisor run ${restarts}/${MAX_RESTARTS})"
    # os.setsid() -> wrapper + nbconvert + kernel get their OWN session/pgid,
    # isolated from any process group the ghost targets
    .venv/bin/python -c "import os,sys,subprocess; os.setsid(); sys.exit(subprocess.call(sys.argv[1:]))" \
        /bin/zsh ./run_binary.sh >> "$SLOG" 2>&1
    rc=$?
    if grep -q "$MARKER" "$LOG" 2>/dev/null; then
        note "run complete (wrapper rc=${rc}) - supervisor exiting"; exit 0
    fi
    note "wrapper DIED rc=${rc} without completion marker - cooling down 15s"
    sleep 15
done

note "GAVE UP: ${MAX_RESTARTS} wrapper lifetimes exhausted - manual attention needed"
exit 1
