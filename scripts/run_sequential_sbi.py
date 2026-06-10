#!/usr/bin/env python
"""Primary workflow: sequential NPE (req #2) -- generation and training, merged.

Sequential SNPE is intrinsically interleaved: round `k`'s simulations must be
drawn from round `(k-1)`'s posterior (`posterior.set_default_x(x_o)`), so
generation and training cannot be split into independent batch jobs run back
to back beyond round 0. `sequential_npe.run_sequential_snpe` therefore owns
the whole loop -- this script just wires together the config-driven pieces
(`template`/`prior`/`frequency_grid`/`Simulator`/the shared mock observation)
and hands them to it.

Usage (cluster-launchable, no interactive prompts):
    python scripts/run_sequential_sbi.py --config config/default_config.yaml
    python scripts/run_sequential_sbi.py --config config/default_config.yaml \\
        --resume-from-round 3   # reload posteriors/{inference,posterior}_round2.pkl and continue
"""
from __future__ import annotations

import argparse
import pickle

from sbi1opht import config as config_mod
from sbi1opht import paths
from sbi1opht.frequency_grid import get_frequency_grid
from sbi1opht.prior import build_prior, prior_param_names
from sbi1opht.sequential_npe import run_sequential_snpe
from sbi1opht.simulator import Simulator, generate_or_load_mock_observation, resolve_device
from sbi1opht.templates import get_template


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True, help="Path to a YAML config (see config/default_config.yaml)")
    parser.add_argument(
        "--resume-from-round", type=int, default=None,
        help="Resume an interrupted run: reload posteriors/{inference,posterior}_round<k-1>.pkl "
             "from this run's output directory and continue from round <k>",
    )
    args = parser.parse_args()

    config = config_mod.load_config(args.config)
    template = get_template(config.template.name)
    grid = get_frequency_grid(config)
    device = resolve_device(config.simulator.device)
    simulator = Simulator(config, template, grid, device=device)
    prior = build_prior(config, template, device=device)  # must match SNPE's training device, see build_prior
    param_names = prior_param_names(template)

    run_dir = paths.OUTPUTS_DIR / config.run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    config_mod.dump_config(config, run_dir / "config_used.yaml")

    x_o, theta_fiducial = generate_or_load_mock_observation(config, simulator, template)
    print(f"mock observation: x_o shape {tuple(x_o.shape)} (run {config.run_name!r}, seed {config.mock_observation.seed})")
    print(f"--- sequential SNPE over {param_names}: {config.training.num_rounds} round(s), "
          f"{config.training.num_simulations_per_round} simulations/round ---")

    start_round = 0
    inference = posterior = None
    if args.resume_from_round is not None:
        start_round = args.resume_from_round
        if start_round <= 0:
            raise ValueError(f"--resume-from-round must be >= 1 (got {start_round}); round 0 has no checkpoint to resume from")
        checkpoint_round = start_round - 1
        posterior_dir = run_dir / "posteriors"
        with open(posterior_dir / f"inference_round{checkpoint_round}.pkl", "rb") as fh:
            inference = pickle.load(fh)
        with open(posterior_dir / f"posterior_round{checkpoint_round}.pkl", "rb") as fh:
            posterior = pickle.load(fh)
        print(f"--- resuming from round {start_round}: reloaded checkpoints from round {checkpoint_round} ---")

    posterior = run_sequential_snpe(
        config, simulator, prior, x_o, template, run_dir,
        start_round=start_round, inference=inference, posterior=posterior,
    )

    final_round = config.training.num_rounds - 1
    out_path = run_dir / "posteriors" / f"posterior_round{final_round}.pkl"
    print(f"\nsequential SNPE done -- final posterior (round {final_round}) at {out_path}")
    print(f"sample with: pickle.load(open({str(out_path)!r}, 'rb')).sample((N,), x=x_o)")


if __name__ == "__main__":
    main()
