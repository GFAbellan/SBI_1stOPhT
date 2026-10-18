#!/bin/bash
# SLURM job script. On an HTCondor cluster use the equivalent
# jobs/htcondor/mcmc.sub instead (see README "HTCondor jobs").
#SBATCH --job-name=sbi1opht_mcmc
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --partition=rome
#SBATCH --time=5:00:00
#SBATCH --output=R-%x.%j.out
#SBATCH --error=R-%x.%j.err
# Uncomment and set if your account has more than one SLURM allocation:
# #SBATCH --account=<your_account>

# Nested-sampling cross-check (scripts/run_mcmc.py, Nautilus): an independent
# posterior estimate over the SAME shared, seed-fixed mock observation that
# run_sequential_sbi.py / generate_or_load_mock_observation produces -- what
# makes an apples-to-apples MCMC-vs-SBI comparison meaningful (req: comparability).
# CPU-only (`nautilus.Sampler` here runs with its default `pool=None`, i.e. no
# multiprocessing -- the --cpus-per-task above just gives NumPy/PyTorch's
# internal BLAS/threading some headroom); no GPU partition needed.
#
# Usage:
#   sbatch jobs/slurm/mcmc.sh [path/to/config.yaml] [--n-live <N>]
# Examples:
#   sbatch jobs/slurm/mcmc.sh
#   sbatch jobs/slurm/mcmc.sh config/my_run.yaml --n-live 3000

module purge
module load 2024

PYTHON=/sw/arch/RHEL9/EB_production/2024/software/Anaconda3/2024.06-1/bin/python3.12
REPO="$HOME/SBI_1stOPhT"
CONFIG="${1:-$REPO/config/default_config.yaml}"
[ "$#" -gt 0 ] && shift   # remaining "$@" forwards straight to run_mcmc.py (e.g. --n-live)

echo "========= Job started at $(date) ========="
echo "config: $CONFIG"
echo "extra args: $*"
cd "$REPO"

# `run_mcmc.py` calls `generate_or_load_mock_observation` itself -- it builds
# (and caches under outputs/<run_name>/mock_observation.h5) the shared mock
# observation if `run_sequential_sbi.py` hasn't already, so this can run first,
# concurrently, or after with identical results either way.
"$PYTHON" -u "$REPO/scripts/run_mcmc.py" --config "$CONFIG" "$@" | stdbuf -oL tr '\r' '\n'

echo "========= Job finished at $(date) ========="
