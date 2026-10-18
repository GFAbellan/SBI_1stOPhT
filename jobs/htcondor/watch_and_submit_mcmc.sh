#!/bin/bash
# HTCondor counterpart of jobs/slurm/watch_and_submit_mcmc.sh. On a SLURM
# cluster use that script instead (see README "SLURM jobs").
#
# Waits until a run's mock observation (outputs/<run_name>/mock_observation.h5,
# written by run_sequential_sbi.py) exists, then submits jobs/htcondor/mcmc.sub
# for the same config. Unlike the SLURM version this is NOT a batch job: HTCondor
# worker nodes cannot submit jobs, so run it in the background on the submit
# (login) node, from the repo root:
#
#   nohup jobs/htcondor/watch_and_submit_mcmc.sh <path/to/config.yaml> ["<extra run_mcmc.py args>"] \
#       > condor-logs/watch_and_submit_mcmc.$(date +%s).out 2>&1 &
# Example:
#   nohup jobs/htcondor/watch_and_submit_mcmc.sh config/my_run.yaml "--n-live 3000" \
#       > condor-logs/watch_and_submit_mcmc.$(date +%s).out 2>&1 &

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
CONFIG="$1"
ARGS="$2"
MOCK="$REPO/$(python3 -c "import yaml; c=yaml.safe_load(open('$CONFIG')); print('outputs/'+c['run_name']+'/mock_observation.h5')")"

echo "Watching for mock: $MOCK"
echo "Will submit: condor_submit jobs/htcondor/mcmc.sub config=$CONFIG args=\"$ARGS\""

until [ -f "$MOCK" ]; do
    sleep 30
done

echo "Mock found at $(date). Submitting MCMC job..."
cd "$REPO"
condor_submit jobs/htcondor/mcmc.sub config="$CONFIG" args="$ARGS"
