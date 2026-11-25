#!/usr/bin/env python
"""All posterior plotting -- subcommands sharing config/model/posterior loading.

    plot_results.py corner        --config cfg.yaml --posterior posteriors/posterior_round4.pkl [--compare-mcmc mcmc/nautilus_samples.npz] [--n-samples 50000] [--param-space cosmo|peak]
    plot_results.py compare       [--runs <run_name> ...] [--mcmc-from <run_name> ...] --param-space cosmo|peak [--labels ...] [--mcmc-labels ...]
    plot_results.py corner-rounds --config cfg.yaml [--rounds 0 1 2 3] [--n-samples 50000]
    plot_results.py loss-curves   --config cfg.yaml [--checkpoint posteriors/training_summary_round4.json] [--round 4]
    plot_results.py signal-bands  --config cfg.yaml [--posterior posteriors/posterior_round4.pkl]
    plot_results.py coverage      --config cfg.yaml [--round 4] [--n-sims 500] [--n-posterior-samples 1000]
    plot_results.py sbc-histogram --config cfg.yaml [--round 4] [--n-sims 500] [--n-posterior-samples 1000] [--n-bins 20] [--band-level 0.99]

`corner` draws `posterior.sample((N,), x=x_o)`, builds a `getdist` triangle
plot via `plotting.make_corner_plot` -- generically over
`SpectralModel.param_names`/`.param_labels` (signal, foreground, then the
`["P", "A"]` noise parameters) -- with an optional `--compare-mcmc` overlay of a `run_mcmc.py`
`nautilus_samples.npz` (both posteriors target the *same* shared mock
observation, see `simulator.generate_or_load_mock_observation`, so the
overlay is an apples-to-apples comparison); `--param-space` re-expresses
both in another parametrization of the signal (e.g. a peak-parametrized
run's posterior as derived cosmo constraints, see `sbi1opht.derived`).
`compare` overlays the final-round SBI posteriors of several runs (plus,
optionally, their Nautilus samples) converted to one common parameter space
-- e.g. a cosmo-parametrized and a peak-parametrized run fit to the same
`x_o` (`mock_observation.reuse_from_run`). `--sbi-cut` (corner, corner-rounds, signal-bands, compare) drops SBI samples
outside a stated range -- e.g. a known spurious mode of the flow -- reporting
how many it removed (and, with `--sbi-cut-label`, tagging the legend); Nautilus
samples are never cut. `corner-rounds` instead overlays
the SBI posteriors from multiple `posterior_round{k}.pkl` checkpoints of the
*same* run (default: every round), one color per round, with no MCMC --
useful for visualizing how the posterior contracts round-over-round.
`loss-curves` reads
`inference.summary` from the run's `training_summary_round*.json` (written
next to every checkpoint), or else straight out of a pickled `inference_round*.pkl`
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
`sbc-histogram` runs the same test but plots the rank histograms themselves
(`plotting.plot_sbc_histograms`), which also reveal bias, not just over- or
underconfidence.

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
import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from sbi.analysis import run_sbc

from sbi1opht import config as config_mod
from sbi1opht import derived, paths, plotting
from sbi1opht.frequency_grid import get_frequency_grid
from sbi1opht.model import SpectralModel
from sbi1opht.prior import build_prior, prior_ranges, spec_plot_limits
from sbi1opht.sequential_npe import load_inference_checkpoint, load_training_summary
from sbi1opht.simulator import Simulator, generate_or_load_mock_observation, resolve_device


def _resolve_path(run_dir: Path, path) -> Path:
    """A bare path resolves relative to `outputs/<run_name>/`; an absolute path is used as-is."""
    path = Path(path)
    return path if path.is_absolute() else run_dir / path


def _load_posterior(path):
    with open(path, "rb") as fh:
        return pickle.load(fh)


def _shared_setup(args):
    return _setup(args.config)


def _setup(config_path):
    config = config_mod.load_config(config_path)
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


def _sbi_label(config, args) -> str:
    label = "Sequential SBI" if config.training.num_rounds > 1 else "Amortized SBI"
    return f"{label} ({args.sbi_cut_label})" if args.sbi_cut and args.sbi_cut_label else label


def _apply_sbi_cut(samples, names, cuts, label):
    """Keep only the SBI samples satisfying every `cuts` entry (`"<param>><value>"` or `"<param><<value>"`).

    For removing a known artifact of the trained flow (e.g. a spurious mode)
    from plots, explicitly: prints the fraction removed. `names` are the
    sampled-space parameter names, i.e. `samples`' columns.
    """
    if not cuts:
        return samples
    keep = np.ones(len(samples), dtype=bool)
    for cut in cuts:
        match = re.fullmatch(r"\s*(\w+)\s*([<>])\s*(\S+)\s*", cut)
        if match is None or match.group(1) not in names:
            raise ValueError(f"--sbi-cut {cut!r}: expected '<param>><value>' or '<param><<value>' with <param> in {names}")
        column, value = samples[:, names.index(match.group(1))], float(match.group(3))
        keep &= column > value if match.group(2) == ">" else column < value
    print(f"--- {label}: --sbi-cut {' '.join(cuts)} keeps {keep.sum()} of {len(samples)} samples ({1 - keep.mean():.2%} removed) ---")
    return samples[keep]


def _final_posterior_samples(config, simulator, run_dir, n_samples):
    """`n_samples` draws from a run's final-round posterior at its own `x_o`, and that `x_o`."""
    posterior_path = run_dir / "posteriors" / f"posterior_round{config.training.num_rounds - 1}.pkl"
    posterior = _load_posterior(posterior_path)
    x_o, _ = generate_or_load_mock_observation(config, simulator)
    print(f"--- drawing {n_samples} samples from {posterior_path} (x = x_o) ---")
    return posterior.sample((n_samples,), x=x_o).detach().cpu().numpy(), x_o


def _load_nautilus(run_dir: Path, path="mcmc/nautilus_samples.npz"):
    """`(samples, weights)` of a `run_mcmc.py` output."""
    with np.load(_resolve_path(run_dir, path)) as npz:
        return npz["samples"], np.exp(npz["log_w"])


def _converted(label, samples, config, model, space, *, weights=None, n_draws=1, rng=None):
    """`derived.to_param_space`, reporting how many samples survive a one-to-many conversion."""
    out = derived.to_param_space(samples, config, model, space, weights=weights, rng=rng, n_draws=n_draws)
    if space not in ("sampled", model.template.parametrization):
        print(f"--- {label}: {len(samples)} samples x {n_draws} draw(s) -> {len(out.samples)} in {space!r} space ---")
    return out


def _cmd_corner(args):
    config, model, grid, simulator, run_dir = _shared_setup(args)
    rng = np.random.default_rng(0)

    posterior_path = _resolve_path(run_dir, args.posterior)
    posterior = _load_posterior(posterior_path)
    x_o, _ = generate_or_load_mock_observation(config, simulator)

    n_samples = args.n_samples if args.n_samples is not None else config.plotting.n_posterior_samples
    print(f"--- drawing {n_samples} samples from {posterior_path} (x = x_o) ---")
    sbi_samples = posterior.sample((n_samples,), x=x_o).detach().cpu().numpy()
    sbi_samples = _apply_sbi_cut(sbi_samples, model.param_names, args.sbi_cut, "SBI")
    sbi = _converted("SBI", sbi_samples, config, model, args.param_space, n_draws=args.derived_draws, rng=rng)
    sample_sets = [{"label": _sbi_label(config, args), "samples": sbi.samples, "color": "blue"}]

    if args.compare_mcmc is not None:
        print(f"--- overlaying MCMC samples from {_resolve_path(run_dir, args.compare_mcmc)} ---")
        mcmc_samples, mcmc_weights = _load_nautilus(run_dir, args.compare_mcmc)
        mcmc = _converted(
            "Nautilus", mcmc_samples, config, model, args.param_space,
            weights=mcmc_weights, n_draws=args.derived_draws, rng=rng,
        )
        sample_sets.insert(0, {"label": "Nautilus", "samples": mcmc.samples, "weights": mcmc.weights, "color": "green"})

    default_name = "corner.pdf" if args.param_space == "sampled" else f"corner_{args.param_space}.pdf"
    out_path = _out_path(run_dir, args.out_name, default_name)
    plotting.make_corner_plot(
        sample_sets,
        names=sbi.names, labels=sbi.labels,
        ranges=sbi.ranges,
        fiducials=sbi.fiducials,
        inset_text=None if args.inset_file is None else Path(args.inset_file).read_text(),
        limits=None if args.prior_limits is None else [
            spec_plot_limits(config.priors.get(name), args.prior_limits) for name in sbi.names
        ],
        drop_far_outliers=not args.keep_outliers,
        out_path=out_path,
    )
    print(f"wrote {out_path}")


def _cmd_compare(args):
    mcmc_runs = args.mcmc_from or []
    if not args.runs and not mcmc_runs:
        raise ValueError("compare needs at least one of --runs (SBI posteriors) and --mcmc-from (Nautilus samples)")
    labels = args.labels or args.runs
    if len(labels) != len(args.runs):
        raise ValueError(f"--labels needs one entry per --runs entry ({len(args.runs)}), got {len(labels)}")
    if args.mcmc_labels is not None and len(args.mcmc_labels) != len(mcmc_runs):
        raise ValueError(f"--mcmc-labels needs one entry per --mcmc-from entry ({len(mcmc_runs)}), got {len(args.mcmc_labels)}")
    label_of = dict(zip(args.runs, labels))
    rng = np.random.default_rng(0)
    run_colors = ["blue", "orange", "purple", "brown", "cyan"]  # no red: that's the fiducial markers
    mcmc_colors = ["green", "black", "gray", "purple", "brown"]

    sets, x_o_ref = [], None
    for i, run in enumerate(args.runs):
        config, model, grid, simulator, run_dir = _setup(paths.OUTPUTS_DIR / run / "config_used.yaml")
        n_samples = args.n_samples if args.n_samples is not None else config.plotting.n_posterior_samples
        samples, x_o = _final_posterior_samples(config, simulator, run_dir, n_samples)
        samples = _apply_sbi_cut(samples, model.param_names, args.sbi_cut, run)
        x_o = x_o.detach().cpu()
        if x_o_ref is None:
            x_o_ref = x_o
        elif x_o.shape != x_o_ref.shape or not torch.equal(x_o, x_o_ref):
            print(f"WARNING: {run}'s x_o differs from {args.runs[0]}'s -- the runs fit different data")
        converted = _converted(run, samples, config, model, args.param_space, n_draws=args.derived_draws, rng=rng)
        sets.append(({"label": label_of[run], "color": run_colors[i % len(run_colors)]}, converted))
    for i, run in enumerate(mcmc_runs):
        config, model, grid, simulator, run_dir = _setup(paths.OUTPUTS_DIR / run / "config_used.yaml")
        samples, weights = _load_nautilus(run_dir)
        converted = _converted(
            f"Nautilus ({run})", samples, config, model, args.param_space,
            weights=weights, n_draws=args.derived_draws, rng=rng,
        )
        label = args.mcmc_labels[i] if args.mcmc_labels else f"Nautilus ({label_of.get(run, run)})"
        style = {"label": label, "color": mcmc_colors[i % len(mcmc_colors)]}
        sets.insert(i, (style, converted))

    # Parameters every set has, in the first SBI run's order (else the first
    # Nautilus set's); range/fiducial from the first set that has one.
    reference = sets[len(mcmc_runs)][1] if args.runs else sets[0][1]
    names = [n for n in reference.names if all(n in s.names for _, s in sets)]
    dropped = sorted({n for _, s in sets for n in s.names} - set(names))
    if dropped:
        print(f"--- not shared by every set, left out: {dropped} ---")

    def first_known(name, field):
        values = [getattr(s, field)[s.names.index(name)] for _, s in sets]
        if field == "ranges":
            return next((v for v in values if v[0] is not None), (None, None))
        return next((v for v in values if v is not None), None)

    sample_sets = []
    for style, s in sets:
        columns = [s.names.index(n) for n in names]
        sample_sets.append({**style, "samples": s.samples[:, columns], "weights": s.weights})

    first_run_dir = paths.OUTPUTS_DIR / (args.runs or mcmc_runs)[0]
    out_path = _out_path(first_run_dir, args.out_name, f"compare_{args.param_space}.pdf")
    plotting.make_corner_plot(
        sample_sets,
        names=names,
        labels=[reference.labels[reference.names.index(n)] for n in names],
        ranges=[first_known(n, "ranges") for n in names],
        fiducials=[first_known(n, "fiducials") for n in names],
        drop_far_outliers=not args.keep_outliers,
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
        samples = _apply_sbi_cut(samples, names, args.sbi_cut, f"round {k}")
        color = cmap(k / max(len(rounds) - 1, 1))
        label = f"round {k} ({args.sbi_cut_label})" if args.sbi_cut and args.sbi_cut_label else f"round {k}"
        sample_sets.append({"label": label, "samples": samples, "color": color})

    out_path = _out_path(run_dir, args.out_name, "corner_rounds.pdf")
    plotting.make_corner_plot(
        sample_sets,
        names=names, labels=labels,
        ranges=prior_ranges(config, model),
        fiducials=fiducials,
        drop_far_outliers=not args.keep_outliers,
        out_path=out_path,
    )
    print(f"wrote {out_path}")


def _cmd_loss_curves(args):
    config, model, grid, simulator, run_dir = _shared_setup(args)

    if args.checkpoint is not None:
        checkpoint_path = _resolve_path(run_dir, args.checkpoint)
    else:
        # the small loss-history JSON if present, else the full inference pickle
        final_round = config.training.num_rounds - 1
        checkpoint_path = run_dir / "posteriors" / f"training_summary_round{final_round}.json"
        if not checkpoint_path.exists():
            checkpoint_path = run_dir / "posteriors" / f"inference_round{final_round}.pkl"

    print(f"--- reading inference.summary from {checkpoint_path} ---")
    if checkpoint_path.suffix == ".json":
        summary = load_training_summary(checkpoint_path)
    else:
        summary = load_inference_checkpoint(checkpoint_path).summary

    rounds = [args.round] if args.round is not None else None
    out_path = _out_path(run_dir, args.out_name, "loss_curves.pdf")
    plotting.plot_loss_curves(summary, rounds=rounds, out_path=out_path)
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
        posterior_samples = _apply_sbi_cut(posterior_samples, model.param_names, args.sbi_cut, "SBI")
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


def _sbc_ranks(args):
    """Shared by `coverage` and `sbc-histogram`: SBC ranks of `--round`'s posterior over fresh calibration trials.

    Returns `(model, run_dir, ranks)`, `ranks` an `(n_sims, n_params)` array.
    """
    config, model, grid, simulator, run_dir = _shared_setup(args)
    # Flags left unset take their value from the config's plotting.calibration.
    for name, value in vars(config.plotting.calibration).items():
        if getattr(args, name, None) is None:
            setattr(args, name, value)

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
    return model, run_dir, ranks.detach().cpu().numpy()


def _cmd_coverage(args):
    model, run_dir, ranks = _sbc_ranks(args)
    out_path = _out_path(run_dir, args.out_name, "coverage.pdf")
    plotting.plot_coverage(
        ranks, args.n_posterior_samples,
        names=model.param_names, labels=model.param_labels, out_path=out_path,
    )
    print(f"wrote {out_path}")


def _cmd_sbc_histogram(args):
    model, run_dir, ranks = _sbc_ranks(args)
    out_path = _out_path(run_dir, args.out_name, "sbc_histogram.pdf")
    plotting.plot_sbc_histograms(
        ranks, args.n_posterior_samples,
        names=model.param_names, labels=model.param_labels,
        n_bins=args.n_bins, band_level=args.band_level, out_path=out_path,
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
    p_corner.add_argument("--param-space", default="sampled", help="Signal parametrization to plot in: 'sampled' (as run), or e.g. 'cosmo'/'peak' to convert (default: sampled)")
    p_corner.add_argument("--inset-file", default=None, help="Text file (e.g. a LaTeX tabular) to print in the plot's empty upper-right corner")
    p_corner.add_argument("--prior-limits", type=float, nargs="?", const=5.0, default=None, metavar="N_SIGMA",
                          help="Axis ranges from the priors: uniform bounds, Gaussian mean +- N_SIGMA sigma (default 5)")
    p_corner.add_argument("--derived-draws", type=int, default=5, help="Candidate draws per sample for one-to-many conversions, e.g. peak -> cosmo (default: 5)")
    p_corner.add_argument("--out-name", default=None, help="Output filename under outputs/<run_name>/plots/ (default: corner.pdf, or corner_<space>.pdf)")
    p_corner.add_argument("--sbi-cut", nargs="+", default=None, help="Keep only SBI samples with e.g. 'log10_A_EMRI>-12.75' (several allowed; Nautilus samples are never cut)")
    p_corner.add_argument("--sbi-cut-label", default=None, help="Optional legend tag for cut SBI samples (default: legend unchanged)")
    p_corner.add_argument("--keep-outliers", action="store_true",
        help="Keep the rare far samples that are dropped by default because they inflate getdist's contours (see plotting.drop_outliers)")
    p_corner.set_defaults(func=_cmd_corner)

    p_compare = subparsers.add_parser("compare", help="Overlay several runs' final posteriors (and Nautilus samples) in one parameter space")
    p_compare.add_argument("--runs", nargs="*", default=[], help="Runs whose final-round SBI posterior to overlay (names under outputs/, each read via its config_used.yaml)")
    p_compare.add_argument("--param-space", required=True, help="Signal parametrization to compare in: 'cosmo', 'peak', or 'sampled' (only if all runs share one)")
    p_compare.add_argument("--mcmc-from", nargs="*", default=None, help="Runs whose mcmc/nautilus_samples.npz to overlay too")
    p_compare.add_argument("--labels", nargs="+", default=None, help="Legend label per --runs entry (default: the run names)")
    p_compare.add_argument("--mcmc-labels", nargs="+", default=None, help="Legend label per --mcmc-from entry (default: 'Nautilus (<run label>)')")
    p_compare.add_argument("--n-samples", type=int, default=None, help="Posterior draws per run (default: each run's config.plotting.n_posterior_samples)")
    p_compare.add_argument("--derived-draws", type=int, default=5, help="Candidate draws per sample for one-to-many conversions, e.g. peak -> cosmo (default: 5)")
    p_compare.add_argument("--out-name", default=None, help="Output filename under outputs/<first --runs, else --mcmc-from, run>/plots/ (default: compare_<space>.pdf)")
    p_compare.add_argument("--sbi-cut", nargs="+", default=None, help="Keep only SBI samples with e.g. 'log10_A_EMRI>-12.75' (several allowed; Nautilus samples are never cut)")
    p_compare.add_argument("--sbi-cut-label", default=None, help="Optional legend tag for cut SBI samples (default: legend unchanged)")
    p_compare.add_argument("--keep-outliers", action="store_true",
        help="Keep the rare far samples that are dropped by default because they inflate getdist's contours (see plotting.drop_outliers)")
    p_compare.set_defaults(func=_cmd_compare)

    p_corner_rounds = subparsers.add_parser("corner-rounds", help="Corner plot overlaying SBI posteriors from multiple rounds (no MCMC)")
    p_corner_rounds.add_argument("--config", required=True, help="Path to a YAML config (see config/default_config.yaml)")
    p_corner_rounds.add_argument("--rounds", type=int, nargs="+", default=None, help="Round indices to overlay (default: every round, 0..num_rounds-1)")
    p_corner_rounds.add_argument("--n-samples", type=int, default=None, help="Posterior draws per round (default: config.plotting.n_posterior_samples)")
    p_corner_rounds.add_argument("--out-name", default=None, help="Output filename under outputs/<run_name>/plots/ (default: corner_rounds.pdf)")
    p_corner_rounds.add_argument("--sbi-cut", nargs="+", default=None, help="Keep only SBI samples with e.g. 'log10_A_EMRI>-12.75' (several allowed; Nautilus samples are never cut)")
    p_corner_rounds.add_argument("--sbi-cut-label", default=None, help="Optional legend tag for cut SBI samples (default: legend unchanged)")
    p_corner_rounds.add_argument("--keep-outliers", action="store_true",
        help="Keep the rare far samples that are dropped by default because they inflate getdist's contours (see plotting.drop_outliers)")
    p_corner_rounds.set_defaults(func=_cmd_corner_rounds)

    p_loss = subparsers.add_parser("loss-curves", help="Per-round training/validation loss curves")
    p_loss.add_argument("--config", required=True, help="Path to a YAML config (see config/default_config.yaml)")
    p_loss.add_argument("--checkpoint", default=None, help="training_summary_round*.json or inference_round*.pkl, relative to outputs/<run_name>/ unless absolute (default: the final round's JSON if present, else its pickle)")
    p_loss.add_argument("--round", type=int, default=None, help="Plot only this round index (default: every round trained so far)")
    p_loss.add_argument("--out-name", default=None, help="Output filename under outputs/<run_name>/plots/ (default: loss_curves.pdf)")
    p_loss.set_defaults(func=_cmd_loss_curves)

    p_bands = subparsers.add_parser("signal-bands", help="Reconstructed signal+foreground+noise credible-interval bands with PLS overlay")
    p_bands.add_argument("--config", required=True, help="Path to a YAML config (see config/default_config.yaml)")
    p_bands.add_argument("--posterior", default=None, help="posterior_round*.pkl, relative to outputs/<run_name>/ unless absolute (omit to plot only the fiducial/injected spectra)")
    p_bands.add_argument("--out-name", default=None, help="Output filename under outputs/<run_name>/plots/ (default: signal_noise_bands.pdf, or injected_spectra.pdf without --posterior)")
    p_bands.add_argument("--sbi-cut", nargs="+", default=None, help="Keep only SBI samples with e.g. 'log10_A_EMRI>-12.75' (several allowed; Nautilus samples are never cut)")
    p_bands.add_argument("--sbi-cut-label", default=None, help="Optional legend tag for cut SBI samples (default: legend unchanged)")
    p_bands.set_defaults(func=_cmd_signal_bands)

    p_coverage = subparsers.add_parser("coverage", help="Simulation-based-calibration coverage (z-z) plot, one panel per parameter")
    p_coverage.add_argument("--config", required=True, help="Path to a YAML config (see config/default_config.yaml)")
    p_coverage.add_argument("--round", type=int, default=None, help="Round whose posterior to test (default: the final round)")
    p_coverage.add_argument("--n-sims", type=int, default=None, help="Fresh calibration (theta, x) pairs from the round's training proposal (default: config.plotting.calibration.n_sims)")
    p_coverage.add_argument("--n-posterior-samples", type=int, default=None, help="Posterior samples drawn per calibration trial for ranking (default: config.plotting.calibration.n_posterior_samples)")
    p_coverage.add_argument("--out-name", default=None, help="Output filename under outputs/<run_name>/plots/ (default: coverage.pdf)")
    p_coverage.set_defaults(func=_cmd_coverage)

    p_sbc = subparsers.add_parser("sbc-histogram", help="Simulation-based-calibration rank histograms, one panel per parameter (shows bias as well as over/underconfidence)")
    p_sbc.add_argument("--config", required=True, help="Path to a YAML config (see config/default_config.yaml)")
    p_sbc.add_argument("--round", type=int, default=None, help="Round whose posterior to test (default: the final round)")
    p_sbc.add_argument("--n-sims", type=int, default=None, help="Fresh calibration (theta, x) pairs from the round's training proposal (default: config.plotting.calibration.n_sims)")
    p_sbc.add_argument("--n-posterior-samples", type=int, default=None, help="Posterior samples drawn per calibration trial for ranking (default: config.plotting.calibration.n_posterior_samples)")
    p_sbc.add_argument("--n-bins", type=int, default=None, help="Histogram bins (default: config.plotting.calibration.n_bins)")
    p_sbc.add_argument("--band-level", type=float, default=None, help="Probability content of the gray binomial band expected under calibration (default: config.plotting.calibration.band_level)")
    p_sbc.add_argument("--out-name", default=None, help="Output filename under outputs/<run_name>/plots/ (default: sbc_histogram.pdf)")
    p_sbc.set_defaults(func=_cmd_sbc_histogram)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
