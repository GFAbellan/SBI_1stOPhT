#!/bin/bash
# HTCondor executable shared by the jobs/htcondor/*.sub files.
# Runs one of the scripts/ entry points with the repo's virtualenv:
#
#   run.sh <script name, e.g. run_sequential_sbi.py> <path/to/config.yaml> [extra script args...]
#
# The venv is `$REPO/.venv` (see README "HTCondor jobs" for how to
# build it); the repo must sit on a filesystem shared with the worker nodes (no file transfer).

# $HOME is not set inside HTCondor jobs, so locate the repo from this script's path.
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
PYTHON="$REPO/.venv/bin/python"
SCRIPT="$1"
CONFIG="$2"
shift 2   # remaining "$@" forwards straight to the script (e.g. --resume-from-round)

# Keep NumPy/PyTorch threading within the CPUs HTCondor allocated to this slot.
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-${_CONDOR_REQUEST_CPUS:-1}}"
export MKL_NUM_THREADS="$OMP_NUM_THREADS"

echo "========= Job started at $(date) on $(hostname) ========="
echo "script: $SCRIPT"
echo "config: $CONFIG"
echo "extra args: $*"
nvidia-smi -L 2>/dev/null
cd "$REPO"

"$PYTHON" -u "$REPO/scripts/$SCRIPT" --config "$CONFIG" "$@" | stdbuf -oL tr '\r' '\n'
status=${PIPESTATUS[0]}

echo "========= Job finished at $(date) (exit $status) ========="
exit "$status"
