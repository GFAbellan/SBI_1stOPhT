#!/bin/bash
# SLURM job script. On an HTCondor cluster use the equivalent
# jobs/htcondor/watch_and_submit_mcmc.sh instead (see README "HTCondor jobs").
#SBATCH --job-name=sbi1opht_watch_mcmc
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --partition=rome
#SBATCH --time=0-06:00:00
#SBATCH --output=R-%x.%j.out
#SBATCH --error=R-%x.%j.err

REPO="$HOME/SBI_1stOPhT"
CONFIG="$1"
MOCK="$REPO/$(python3 -c "import yaml; c=yaml.safe_load(open('$CONFIG')); print('outputs/'+c['run_name']+'/mock_observation.h5')")"

echo "Watching for mock: $MOCK"
echo "Will submit: sbatch $REPO/jobs/slurm/mcmc.sh $CONFIG"

until [ -f "$MOCK" ]; do
    sleep 30
done

echo "Mock found at $(date). Submitting MCMC job..."
sbatch "$REPO/jobs/slurm/mcmc.sh" "$CONFIG"
