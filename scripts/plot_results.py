#!/usr/bin/env python
"""All posterior plotting -- three subcommands sharing config/template/posterior loading.

    plot_results.py corner       --config cfg.yaml --posterior posteriors/posterior_round4.pkl [--compare-mcmc mcmc/nautilus_samples.npz] [--n-samples 50000]
    plot_results.py loss-curves  --config cfg.yaml [--checkpoint posteriors/inference_round4.pkl] [--round 4]
    plot_results.py signal-bands --config cfg.yaml --posterior posteriors/posterior_round4.pkl

`corner` draws `posterior.sample((N,), x=x_o)`, builds a `getdist` triangle
plot via `plotting.make_corner_plot` -- generically over
`template.param_names`/`.param_labels` plus the fixed `["P", "A"]` noise
parameters -- with an optional `--compare-mcmc` overlay of a `run_mcmc.py`
`nautilus_samples.npz` (both posteriors target the *same* shared mock
observation, see `simulator.generate_or_load_mock_observation`, so the
overlay is an apples-to-apples comparison). `loss-curves` reads
`inference.summary` straight out of a pickled `inference_round*.pkl`
checkpoint (see `plotting.plot_loss_curves`'s docstring for why
this needs no TensorBoard parsing). `signal-bands` is the standalone
reconstructed-signal-and-noise figure (see
`plotting.plot_signal_noise_bands`).

`--posterior`/`--compare-mcmc`/`--checkpoint` paths resolve relative to
`outputs/<run_name>/` (so e.g. `--posterior posteriors/posterior_round4.pkl`
is enough); absolute paths are used as-is. Figures are written to
`outputs/<run_name>/plots/`.

Usage (cluster-launchable, no interactive prompts) -- see the subcommand
lines above; all three additionally accept `--out-name <filename.pdf>` to
override the default output filename.
"""
from __future__ import annotations

import argparse
import pickle
from pathlib import Path

import numpy as np

from sbi1opht import config as config_mod
from sbi1opht import paths, plotting
from sbi1opht.frequency_grid import get_frequency_grid
from sbi1opht.prior import prior_param_names, prior_ranges
from sbi1opht.sequential_npe import load_inference_checkpoint
from sbi1opht.simulator import Simulator, generate_or_load_mock_observation, resolve_device
from sbi1opht.templates import get_template


def _resolve_path(run_dir: Path, path) -> Path:
    """A bare path resolves relative to `outputs/<run_name>/`; an absolute path is used as-is."""
    path = Path(path)
    return path if path.is_absolute() else run_dir / path


def _load_posterior(path):
    with open(path, "rb") as fh:
        return pickle.load(fh)


def _names_and_labels(template):
    """`prior.prior_param_names` order: the template's signal parameters, then the fixed noise pair.

    Labels mirror `Plots_bubbles.ipynb` cell 20's hard-coded `[..., r"$A_p$", r"$A_{\\rm acc}$"]`
    tail -- generalized by reading the signal-parameter labels off
    `template.param_labels` (a new template supplies its own).
    """
    return [*template.param_names, "P", "A"], [*template.param_labels, r"$A_p$", r"$A_{\rm acc}$"]


def _shared_setup(args):
    config = config_mod.load_config(args.config)
    template = get_template(config.template.name)
    grid = get_frequency_grid(config)
    device = resolve_device(config.simulator.device)
    simulator = Simulator(config, template, grid, device=device)
    run_dir = paths.OUTPUTS_DIR / config.run_name
    plotting.apply_paper_style()
    return config, template, grid, simulator, run_dir


def _out_path(run_dir: Path, out_name: str, default_name: str) -> Path:
    out_dir = run_dir / "plots"
    out_dir.mkdir(parents=True, exist_ok=True)
    return out_dir / (out_name or default_name)


def _cmd_corner(args):
    config, template, grid, simulator, run_dir = _shared_setup(args)
    names, labels = _names_and_labels(template)

    posterior_path = _resolve_path(run_dir, args.posterior)
    posterior = _load_posterior(posterior_path)
    x_o, theta_fiducial = generate_or_load_mock_observation(config, simulator, template)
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

    plot_limits = None
    if args.plot_range:
        valid = set(names)
        plot_limits = {}
        for param, lo, hi in args.plot_range:
            if param not in valid:
                raise SystemExit(
                    f"--plot-range: unknown parameter {param!r}. "
                    f"Valid names: {sorted(valid)}"
                )
            plot_limits[param] = (float(lo), float(hi))

    out_path = _out_path(run_dir, args.out_name, "corner.pdf")
    plotting.make_corner_plot(
        sample_sets,
        names=names, labels=labels,
        ranges=prior_ranges(config, template),
        plot_limits=plot_limits,
        fiducials=fiducials,
        out_path=out_path,
    )
    print(f"wrote {out_path}")


def _cmd_loss_curves(args):
    config, template, grid, simulator, run_dir = _shared_setup(args)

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
    config, template, grid, simulator, run_dir = _shared_setup(args)

    posterior_path = _resolve_path(run_dir, args.posterior)
    posterior = _load_posterior(posterior_path)
    x_o, theta_fiducial = generate_or_load_mock_observation(config, simulator, template)
    fiducial_theta = theta_fiducial.detach().cpu().numpy().reshape(-1)

    n_samples = config.plotting.n_posterior_samples
    print(f"--- drawing {n_samples} samples from {posterior_path} (x = x_o) ---")
    posterior_samples = posterior.sample((n_samples,), x=x_o).detach().cpu().numpy()

    rs_cfg = config.plotting.reconstructed_signal
    pls_curve = plotting.load_pls_curve(paths.DATA_DIR / config.plotting.pls_file)

    out_path = _out_path(run_dir, args.out_name, "signal_noise_bands.pdf")
    plotting.plot_signal_noise_bands(
        grid.f_eval.detach().cpu().numpy(),
        template,
        posterior_samples,
        fiducial_theta,
        pls_curve=pls_curve,
        central_statistic=rs_cfg.central_statistic,
        credible_intervals=tuple(rs_cfg.credible_intervals),
        n_theta_draws=rs_cfg.n_theta_draws,
        out_path=out_path,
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
    p_corner.add_argument(
        "--plot-range", nargs=3, metavar=("PARAM", "LOW", "HIGH"), action="append", default=None,
        help=(
            "Override the axis display range for one parameter: PARAM LOW HIGH "
            "(e.g. --plot-range log10_T 1.8 2.2). Repeatable. Does not affect "
            "the KDE prior-support bounds passed to MCSamples."
        ),
    )
    p_corner.set_defaults(func=_cmd_corner)

    p_loss = subparsers.add_parser("loss-curves", help="Per-round training/validation loss curves")
    p_loss.add_argument("--config", required=True, help="Path to a YAML config (see config/default_config.yaml)")
    p_loss.add_argument("--checkpoint", default=None, help="inference_round*.pkl, relative to outputs/<run_name>/ unless absolute (default: the final round's)")
    p_loss.add_argument("--round", type=int, default=None, help="Plot only this round index (default: every round trained so far)")
    p_loss.add_argument("--out-name", default=None, help="Output filename under outputs/<run_name>/plots/ (default: loss_curves.pdf)")
    p_loss.set_defaults(func=_cmd_loss_curves)

    p_bands = subparsers.add_parser("signal-bands", help="Reconstructed signal+noise credible-interval bands with PLS overlay")
    p_bands.add_argument("--config", required=True, help="Path to a YAML config (see config/default_config.yaml)")
    p_bands.add_argument("--posterior", required=True, help="posterior_round*.pkl, relative to outputs/<run_name>/ unless absolute")
    p_bands.add_argument("--out-name", default=None, help="Output filename under outputs/<run_name>/plots/ (default: signal_noise_bands.pdf)")
    p_bands.set_defaults(func=_cmd_signal_bands)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
