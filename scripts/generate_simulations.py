#!/usr/bin/env python
"""Standalone prior-sampling simulation tool.

Independently useful outside the sequential-SNPE loop (which generates its
own per-round batches inline, see `sequential_npe.run_sequential_snpe`):
held-out evaluation/validation sets, debugging the simulator on a fresh
prior draw, or building a baseline dataset for a future non-sequential
comparison. Draws `theta ~ prior`, simulates `x = simulator(theta)`
(chunked + progress-barred, req #12), and writes it batch-fashion via
`io_utils.write_batches` (req #11) to
`outputs/<run_name>/simulations/<label>/`.

Usage (cluster-launchable, no interactive prompts):
    python scripts/generate_simulations.py --config config/default_config.yaml \\
        --n-simulations 10000 [--label eval_set] [--seed 0]
"""
from __future__ import annotations

import argparse

import torch

from sbi1opht import config as config_mod
from sbi1opht import io_utils, paths
from sbi1opht.frequency_grid import get_frequency_grid
from sbi1opht.prior import build_prior, prior_param_names
from sbi1opht.simulator import Simulator, resolve_device
from sbi1opht.templates import get_template


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True, help="Path to a YAML config (see config/default_config.yaml)")
    parser.add_argument("--n-simulations", type=int, required=True, help="Number of prior draws to simulate")
    parser.add_argument(
        "--label", default="standalone",
        help="Names the output directory outputs/<run_name>/simulations/<label>/ (default: 'standalone')",
    )
    parser.add_argument("--seed", type=int, default=None, help="Optional seed for reproducible prior draws + noise realizations")
    args = parser.parse_args()

    config = config_mod.load_config(args.config)
    template = get_template(config.template.name)
    grid = get_frequency_grid(config)
    device = resolve_device(config.simulator.device)
    simulator = Simulator(config, template, grid, device=device)
    prior = build_prior(config, template, device=device)
    param_names = prior_param_names(template)

    run_dir = paths.OUTPUTS_DIR / config.run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    config_mod.dump_config(config, run_dir / "config_used.yaml")

    generator = None
    if args.seed is not None:
        generator = torch.Generator(device=device).manual_seed(args.seed)
        torch.manual_seed(args.seed)  # also seeds prior.sample's draws

    print(f"--- drawing {args.n_simulations} samples from the prior over {param_names} ---")
    theta = prior.sample((args.n_simulations,))
    x = simulator(theta, generator=generator)
    print(f"theta shape {tuple(theta.shape)}, x shape {tuple(x.shape)}, finite: {bool(torch.isfinite(x).all())}")

    out_dir = run_dir / "simulations" / args.label
    manifest = io_utils.write_batches(
        out_dir, x, theta,
        batch_size=config.storage.batch_size,
        param_names=param_names,
        config_hash=config.simulation_hash,
        compression=config.storage.compression,
        show_progress=config.progress.show_simulation_progress,
    )
    print(f"\nwrote {manifest['n_batches']} batches ({manifest['total_sims']} sims, data_length={manifest['data_length']}) -> {out_dir}")


if __name__ == "__main__":
    main()
