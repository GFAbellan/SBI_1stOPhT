#!/bin/bash
# SLURM job script. On an HTCondor cluster use the equivalent
# jobs/htcondor/generate_simulations.sub instead (see README "HTCondor jobs").
#SBATCH --job-name=sbi1opht_generate_simulations
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=18
#SBATCH --gpus=1
#SBATCH --partition=gpu_a100
#SBATCH --time=4:00:00
#SBATCH --output=R-%x.%j.out
#SBATCH --error=R-%x.%j.err
# Uncomment and set if your account has more than one SLURM allocation:
# #SBATCH --account=<your_account>

# Standalone prior-sampling tool (scripts/generate_simulations.py): builds a
# held-out evaluation/validation set, debugs the Simulator on a fresh prior
# draw, or seeds a future non-sequential baseline -- independently useful
# *outside* the sequential-SNPE loop, which generates its own per-round batches
# inline (see jobs/slurm/sequential_sbi.sh). Same GPU-batched Simulator, hence the
# same partition/module setup.
#
# Usage (--n-simulations is required by the script):
#   sbatch jobs/slurm/generate_simulations.sh [path/to/config.yaml] -- --n-simulations <N> [--label <name>] [--seed <seed>]
# Example:
#   sbatch jobs/slurm/generate_simulations.sh config/default_config.yaml -- --n-simulations 20000 --label eval_set --seed 0
# (the literal "--" separates the optional config path from generate_simulations.py's own flags;
#  omit the config path entirely to use config/default_config.yaml: `sbatch jobs/slurm/generate_simulations.sh -- --n-simulations 20000`)

module purge
module load 2024
module load CUDA/12.6.0
module load cuDNN/9.5.0.50-CUDA-12.6.0

PYTHON=/sw/arch/RHEL9/EB_production/2024/software/Anaconda3/2024.06-1/bin/python3.12
REPO="$HOME/SBI_1stOPhT"

CONFIG="$REPO/config/default_config.yaml"
if [ "$1" != "--" ]; then
    CONFIG="$1"
    shift
fi
shift   # drop the "--" separator; remaining "$@" forwards straight to generate_simulations.py

echo "========= Job started at $(date) ========="
echo "config: $CONFIG"
echo "generate_simulations.py args: $*"
cd "$REPO"

"$PYTHON" -u "$REPO/scripts/generate_simulations.py" --config "$CONFIG" "$@" | tr '\r' '\n'

echo "========= Job finished at $(date) ========="
