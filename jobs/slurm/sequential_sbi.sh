#!/bin/bash
# SLURM job script. On an HTCondor cluster use the equivalent
# jobs/htcondor/sequential_sbi.sub instead (see README "HTCondor jobs").
#SBATCH --job-name=sbi1opht_sequential_sbi
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=18
#SBATCH --gpus=1
#SBATCH --partition=gpu_h100
#SBATCH --time=5:00:00
#SBATCH --output=R-%x.%j.out
#SBATCH --error=R-%x.%j.err
# Uncomment and set if your account has more than one SLURM allocation:
# #SBATCH --account=<your_account>

# Primary SBI workflow (req #2/#9): the merged sequential-NPE generation+training
# loop (scripts/run_sequential_sbi.py -> sequential_npe.run_sequential_snpe). One
# GPU is plenty -- the simulator and SNPE_C training both run on it, and
# `config.simulator.simulation_batch_size` is the GPU-throughput knob (decoupled
# from `config.storage.batch_size`, the on-disk batch size).
#
# Usage:
#   sbatch jobs/slurm/sequential_sbi.sh [path/to/config.yaml] [extra run_sequential_sbi.py args...]
# Examples:
#   sbatch jobs/slurm/sequential_sbi.sh
#   sbatch jobs/slurm/sequential_sbi.sh config/my_run.yaml
#   sbatch jobs/slurm/sequential_sbi.sh config/my_run.yaml --resume-from-round 3

module purge
module load 2024
module load CUDA/12.6.0
module load cuDNN/9.5.0.50-CUDA-12.6.0

PYTHON=/sw/arch/RHEL9/EB_production/2024/software/Anaconda3/2024.06-1/bin/python3.12
REPO="$HOME/SBI_1stOPhT"
CONFIG="${1:-$REPO/config/default_config.yaml}"
[ "$#" -gt 0 ] && shift   # remaining "$@" forwards straight to run_sequential_sbi.py (e.g. --resume-from-round)

echo "========= Job started at $(date) ========="
echo "config: $CONFIG"
echo "extra args: $*"
cd "$REPO"

# Sequential SNPE is intrinsically interleaved -- round k's simulations must be
# drawn from round (k-1)'s posterior (proposal=posterior.set_default_x(x_o)), so
# the whole multi-round loop runs as a single job here (it cannot be split into
# independent generation/training batch steps beyond round 0, see
# sequential_npe.run_sequential_snpe's docstring). If config.training.num_rounds
# does not finish within the walltime above, `run_sequential_snpe` has already
# checkpointed posteriors/{inference,posterior}_round<k>.pkl after every
# completed round -- resubmit with the SAME run_name and:
#   sbatch jobs/slurm/sequential_sbi.sh "$CONFIG" --resume-from-round <k>
"$PYTHON" -u "$REPO/scripts/run_sequential_sbi.py" --config "$CONFIG" "$@" | stdbuf -oL tr '\r' '\n'

echo "========= Job finished at $(date) ========="
