#!/usr/bin/env python
"""All posterior plotting -- subcommands sharing config/model/posterior loading.

    plot_results.py corner        --config cfg.yaml --posterior posteriors/posterior_round4.pkl [--compare-mcmc mcmc/nautilus_samples.npz] [--n-samples 50000]
    plot_results.py corner-rounds --config cfg.yaml [--rounds 0 1 2 3] [--n-samples 50000]
    plot_results.py loss-curves   --config cfg.yaml [--checkpoint posteriors/inference_round4.pkl] [--round 4]
    plot_results.py signal-bands  --config cfg.yaml [--posterior posteriors/posterior_round4.pkl]
    plot_results.py coverage      --config cfg.yaml [--round 4] [--n-sims 500] [--n-posterior-samples 1000]

`corner` draws `posterior.sample((N,), x=x_o)`, builds a `getdist` triangle
plot via `plotting.make_corner_plot` -- generically over
`SpectralModel.param_names`/`.param_labels` (signal, foreground, then the
`["P", "A"]` noise parameters) -- with an optional `--compare-mcmc` overlay of a `run_mcmc.py`
`nautilus_samples.npz` (both posteriors target the *same* shared mock
observation, see `simulator.generate_or_load_mock_observation`, so the
overlay is an apples-to-apples comparison). `corner-rounds` instead overlays
the SBI posteriors from multiple `posterior_round{k}.pkl` checkpoints of the
*same* run (default: every round), one color per round, with no MCMC --
useful for visualizing how the posterior contracts round-over-round.
`loss-curves` reads
`inference.summary` straight out of a pickled `inference_round*.pkl`
checkpoint (see `plotting.plot_loss_curves`'s docstring for why
this needs no TensorBoard parsing). `signal-bands` is the standalone
reconstructed signal/foreground/noise figure (see
`plotting.plot_signal_noise_bands`); without `--posterior` it draws only
the fiducial (injected) spectra from the config -- a pre-run sanity check
that needs no trained posterior and simulates nothing. `coverage` runs a simulation-based-
calibration test (`sbi.analysis.run_sbc`) against `--n-sims` fresh
`(theta, x)` pairs drawn from `--round`'s own training proposal (the prior
for round 0; `posterior_{round-1}.set_default_x(x_o)` for any later round --
*not* the bare prior, see `_cmd_coverage`'s comment for why) and plots one
z-z/coverage panel per parameter (see `plotting.plot_coverage`'s docstring).

`--posterior`/`--compare-mcmc`/`--checkpoint` paths resolve relative to
`outputs/<run_name>/` (so e.g. `--posterior posteriors/posterior_round4.pkl`
is enough); absolute paths are used as-is. Figures are written to
`outputs/<run_name>/plots/`.

Usage (cluster-launchable, no interactive prompts) -- see the subcommand
lines above; every subcommand additionally accepts `--out-name <filename.pdf>`
to override the default output filename.
"""
from __future__ import annotations

import argparse
import pickle
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from sbi.analysis import run_sbc

from sbi1opht import config as config_mod
from sbi1opht import paths, plotting
from sbi1opht.frequency_grid import get_frequency_grid
from sbi1opht.model import SpectralModel
from sbi1opht.prior import build_prior, prior_ranges
from sbi1opht.sequential_npe import load_inference_checkpoint
from sbi1opht.simulator import Simulator, generate_or_load_mock_observation, resolve_device


def _resolve_path(run_dir: Path, path) -> Path:
    """A bare path resolves relative to `outputs/<run_name>/`; an absolute path is used as-is."""
    path = Path(path)
    return path if path.is_absolute() else run_dir / path


def _load_posterior(path):
    with open(path, "rb") as fh:
        return pickle.load(fh)


def _shared_setup(args):
    config = config_mod.load_config(args.config)
    model = SpectralModel.from_config(config)
    grid = get_frequency_grid(config)
    device = resolve_device(config.simulator.device)
    simulator = Simulator(config, model, grid, device=device)
    run_dir = paths.OUTPUTS_DIR / config.run_name
    plotting.apply_paper_style()
    return config, model, grid, simulator, run_dir


def _out_path(run_dir: Path, out_name: str, default_name: str) -> Path:
    out_dir = run_dir / "plots"
    out_dir.mkdir(parents=True, exist_ok=True)
    return out_dir / (out_name or default_name)


def _cmd_corner(args):
    config, model, grid, simulator, run_dir = _shared_setup(args)
    names, labels = model.param_names, model.param_labels

    posterior_path = _resolve_path(run_dir, args.posterior)
    posterior = _load_posterior(posterior_path)
    x_o, theta_fiducial = generate_or_load_mock_observation(config, simulator)
    fiducials = theta_fiducial.detach().cpu().numpy().reshape(-1).tolist()

    n_samples = args.n_samples if args.n_samples is not None else config.plotting.n_posterior_samples
    print(f"--- drawing {n_samples} samples from {posterior_path} (x = x_o) ---")
    sbi_samples = posterior.sample((n_samples,), x=x_o).detach().cpu().numpy()
    sample_sets = [{"label": "Sequential SBI", "samples": sbi_samples, "color": "blue"}]

    if args.compare_mcmc is not None:
        mcmc_path = _resolve_path(run_dir, args.compare_mcmc)
        print(f"--- overlaying MCMC samples from {mcmc_path} ---")
        with np.load(mcmc_path) as npz:
            mcmc_samples, log_w = npz["samples"], npz["log_w"]
        sample_sets.insert(0, {
            "label": "Nautilus", "samples": mcmc_samples,
            "weights": np.exp(log_w), "color": "green",
        })

    out_path = _out_path(run_dir, args.out_name, "corner.pdf")
    plotting.make_corner_plot(
        sample_sets,
        names=names, labels=labels,
        ranges=prior_ranges(config, model),
        fiducials=fiducials,
        out_path=out_path,
    )
    print(f"wrote {out_path}")


def _cmd_corner_rounds(args):
    config, model, grid, simulator, run_dir = _shared_setup(args)
    names, labels = model.param_names, model.param_labels

    x_o, theta_fiducial = generate_or_load_mock_observation(config, simulator)
    fiducials = theta_fiducial.detach().cpu().numpy().reshape(-1).tolist()

    rounds = args.rounds if args.rounds is not None else list(range(config.training.num_rounds))
    n_samples = args.n_samples if args.n_samples is not None else config.plotting.n_posterior_samples

    cmap = plt.get_cmap("viridis")
    sample_sets = []
    for k in rounds:
        posterior_path = run_dir / "posteriors" / f"posterior_round{k}.pkl"
        posterior = _load_posterior(posterior_path)
        print(f"--- drawing {n_samples} samples from {posterior_path} (x = x_o) ---")
        samples = posterior.sample((n_samples,), x=x_o).detach().cpu().numpy()
        color = cmap(k / max(len(rounds) - 1, 1))
        sample_sets.append({"label": f"round {k}", "samples": samples, "color": color})

    out_path = _out_path(run_dir, args.out_name, "corner_rounds.pdf")
    plotting.make_corner_plot(
        sample_sets,
        names=names, labels=labels,
        ranges=prior_ranges(config, model),
        fiducials=fiducials,
        out_path=out_path,
    )
    print(f"wrote {out_path}")


def _cmd_loss_curves(args):
    config, model, grid, simulator, run_dir = _shared_setup(args)

    if args.checkpoint is not None:
        checkpoint_path = _resolve_path(run_dir, args.checkpoint)
    else:
        final_round = config.training.num_rounds - 1
        checkpoint_path = run_dir / "posteriors" / f"inference_round{final_round}.pkl"

    print(f"--- reading inference.summary from {checkpoint_path} ---")
    inference = load_inference_checkpoint(checkpoint_path)

    rounds = [args.round] if args.round is not None else None
    out_path = _out_path(run_dir, args.out_name, "loss_curves.pdf")
    plotting.plot_loss_curves(inference.summary, rounds=rounds, out_path=out_path)
    print(f"wrote {out_path}")


def _cmd_signal_bands(args):
    config, model, grid, simulator, run_dir = _shared_setup(args)

    if args.posterior is None:
        # Fiducial-only: the same theta the mock observation is built from, read
        # straight from the config -- no x_o is generated or loaded.
        fiducial_theta = np.array([config.fiducials[name] for name in model.param_names])
        posterior_samples = None
        default_name = "injected_spectra.pdf"
    else:
        posterior_path = _resolve_path(run_dir, args.posterior)
        posterior = _load_posterior(posterior_path)
        x_o, theta_fiducial = generate_or_load_mock_observation(config, simulator)
        fiducial_theta = theta_fiducial.detach().cpu().numpy().reshape(-1)

        n_samples = config.plotting.n_posterior_samples
        print(f"--- drawing {n_samples} samples from {posterior_path} (x = x_o) ---")
        posterior_samples = posterior.sample((n_samples,), x=x_o).detach().cpu().numpy()
        default_name = "signal_noise_bands.pdf"

    rs_cfg = config.plotting.reconstructed_signal
    pls_curve = plotting.load_pls_curve(paths.DATA_DIR / config.plotting.pls_file)

    out_path = _out_path(run_dir, args.out_name, default_name)
    plotting.plot_signal_noise_bands(
        grid.f_eval.detach().cpu().numpy(),
        model,
        posterior_samples,
        fiducial_theta,
        pls_curve=pls_curve,
        central_statistic=rs_cfg.central_statistic,
        credible_intervals=tuple(rs_cfg.credible_intervals),
        n_theta_draws=rs_cfg.n_theta_draws,
        out_path=out_path,
    )
    print(f"wrote {out_path}")


def _cmd_coverage(args):
    config, model, grid, simulator, run_dir = _shared_setup(args)
    names, labels = model.param_names, model.param_labels

    round_idx = args.round if args.round is not None else config.training.num_rounds - 1
    posterior_path = run_dir / "posteriors" / f"posterior_round{round_idx}.pkl"
    posterior = _load_posterior(posterior_path)

    # Calibration (theta, x) pairs must be drawn from round `round_idx`'s own
    # training proposal, not the bare prior: round 0 trains on prior draws,
    # but every later round trains on `posterior_{k-1}.set_default_x(x_o)`
    # (see `sequential_npe.run_sequential_snpe`) -- i.e. theta concentrated
    # near the actual observation. SNPE_C's atomic loss makes the trained
    # posterior asymptotically correct *under the original prior* regardless
    # of proposal, but the network is only ever exercised on x's drawn from
    # that proposal; querying it at x's from the full prior (far outside that
    # support, for round >= 1) drives its rejection-sampler acceptance rate to
    # ~0% and the flow's rational-quadratic spline NaNs out. The proposal-
    # matched draws below are this run's only numerically valid calibration
    # set for round >= 1 -- a *local* coverage test around x_o, which is also
    # the practically relevant one (it is the only region the trained
    # posterior is ever actually queried at downstream).
    if round_idx == 0:
        proposal = build_prior(config, model, device=simulator.device)
        proposal_desc = "the prior"
    else:
        x_o, _ = generate_or_load_mock_observation(config, simulator)
        prev_posterior = _load_posterior(run_dir / "posteriors" / f"posterior_round{round_idx - 1}.pkl")
        proposal = prev_posterior.set_default_x(x_o)
        proposal_desc = f"round {round_idx - 1}'s x_o-focused proposal"

    print(f"--- simulating {args.n_sims} fresh (theta, x) calibration pairs from {proposal_desc} ---")
    theta_cal = proposal.sample((args.n_sims,))
    x_cal = simulator(theta_cal)

    print(
        f"--- running SBC against {posterior_path} "
        f"({args.n_posterior_samples} posterior samples/trial) ---"
    )
    ranks, _ = run_sbc(
        theta_cal, x_cal, posterior,
        num_posterior_samples=args.n_posterior_samples,
        show_progress_bar=True,
    )

    out_path = _out_path(run_dir, args.out_name, "coverage.pdf")
    plotting.plot_coverage(
        ranks.detach().cpu().numpy(), args.n_posterior_samples,
        names=names, labels=labels, out_path=out_path,
    )
    print(f"wrote {out_path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    subparsers = parser.add_subparsers(dest="command", required=True)

    p_corner = subparsers.add_parser("corner", help="Posterior corner/triangle plot, optionally overlaid with an MCMC cross-check")
    p_corner.add_argument("--config", required=True, help="Path to a YAML config (see config/default_config.yaml)")
    p_corner.add_argument("--posterior", required=True, help="posterior_round*.pkl, relative to outputs/<run_name>/ unless absolute")
    p_corner.add_argument("--compare-mcmc", default=None, help="run_mcmc.py's nautilus_samples.npz to overlay, relative to outputs/<run_name>/ unless absolute")
    p_corner.add_argument("--n-samples", type=int, default=None, help="Posterior draws (default: config.plotting.n_posterior_samples)")
    p_corner.add_argument("--out-name", default=None, help="Output filename under outputs/<run_name>/plots/ (default: corner.pdf)")
    p_corner.set_defaults(func=_cmd_corner)

    p_corner_rounds = subparsers.add_parser("corner-rounds", help="Corner plot overlaying SBI posteriors from multiple rounds (no MCMC)")
    p_corner_rounds.add_argument("--config", required=True, help="Path to a YAML config (see config/default_config.yaml)")
    p_corner_rounds.add_argument("--rounds", type=int, nargs="+", default=None, help="Round indices to overlay (default: every round, 0..num_rounds-1)")
    p_corner_rounds.add_argument("--n-samples", type=int, default=None, help="Posterior draws per round (default: config.plotting.n_posterior_samples)")
    p_corner_rounds.add_argument("--out-name", default=None, help="Output filename under outputs/<run_name>/plots/ (default: corner_rounds.pdf)")
    p_corner_rounds.set_defaults(func=_cmd_corner_rounds)

    p_loss = subparsers.add_parser("loss-curves", help="Per-round training/validation loss curves")
    p_loss.add_argument("--config", required=True, help="Path to a YAML config (see config/default_config.yaml)")
    p_loss.add_argument("--checkpoint", default=None, help="inference_round*.pkl, relative to outputs/<run_name>/ unless absolute (default: the final round's)")
    p_loss.add_argument("--round", type=int, default=None, help="Plot only this round index (default: every round trained so far)")
    p_loss.add_argument("--out-name", default=None, help="Output filename under outputs/<run_name>/plots/ (default: loss_curves.pdf)")
    p_loss.set_defaults(func=_cmd_loss_curves)

    p_bands = subparsers.add_parser("signal-bands", help="Reconstructed signal+foreground+noise credible-interval bands with PLS overlay")
    p_bands.add_argument("--config", required=True, help="Path to a YAML config (see config/default_config.yaml)")
    p_bands.add_argument("--posterior", default=None, help="posterior_round*.pkl, relative to outputs/<run_name>/ unless absolute (omit to plot only the fiducial/injected spectra)")
    p_bands.add_argument("--out-name", default=None, help="Output filename under outputs/<run_name>/plots/ (default: signal_noise_bands.pdf, or injected_spectra.pdf without --posterior)")
    p_bands.set_defaults(func=_cmd_signal_bands)

    p_coverage = subparsers.add_parser("coverage", help="Simulation-based-calibration coverage (z-z) plot, one panel per parameter")
    p_coverage.add_argument("--config", required=True, help="Path to a YAML config (see config/default_config.yaml)")
    p_coverage.add_argument("--round", type=int, default=None, help="Round whose posterior to test (default: the final round)")
    p_coverage.add_argument("--n-sims", type=int, default=500, help="Fresh prior-drawn calibration (theta, x) pairs (default: 500)")
    p_coverage.add_argument("--n-posterior-samples", type=int, default=1000, help="Posterior samples drawn per calibration trial for ranking (default: 1000)")
    p_coverage.add_argument("--out-name", default=None, help="Output filename under outputs/<run_name>/plots/ (default: coverage.pdf)")
    p_coverage.set_defaults(func=_cmd_coverage)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
