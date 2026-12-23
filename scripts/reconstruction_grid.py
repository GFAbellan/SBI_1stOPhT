#!/usr/bin/env python
"""Reconstruction precision of the peak parameters over a grid of injected signals (amortized NPE).

An amortized (single-round) posterior gives p(theta | x) for any x simulated from the
prior, so it can be evaluated on many mock observations without retraining. For each
injected (f_peak, h^2 Omega_peak) on a grid, `compute` simulates `--n-realizations`
independent mock observations (noise and foreground amplitudes, if any, at their
fiducials), samples the run's posterior for each, and computes the 95%-reconstruction
precision of arXiv:2607.15219, eq. (13), for f_peak and h^2 Omega_peak:

    delta [%] = (hi - lo) / injected * 100,

with [lo, hi] the 95% highest-density interval of the posterior on the *linear*
parameter (samples of log10 f_peak / log10 A_peak are converted with 10**x first).

Two grids:
  coarse (default)  7 x 7 injections (f_peak half-decades around 2 mHz, h^2 Omega_peak every
                    half decade), shown cell by cell by `plot`;
  dense             a regular grid (default 0.1 dex) over the same plotting range (the outer
                    cell edges of the coarse grid), from which `plot-contours` draws iso-contours
                    of fixed precision.

Everything is stored in outputs/<run_name>/reconstruction/precision_<grid>.npz (per-
realization values, HDI bounds, medians, settings, timings), so the plot commands only read
that file and plot aesthetics can be changed without recomputing.

Posteriors are sampled in batches of mocks directly from the flow, with the same rejection
of samples outside the prior support as sbi's DirectPosterior.sample (~3x faster on CPU).

Usage:
    python scripts/reconstruction_grid.py compute --config outputs/<run>/config_used.yaml [--grid coarse|dense] [--n-realizations 20] [--n-samples 10000]
    python scripts/reconstruction_grid.py plot --config outputs/<run1>/config_used.yaml [--config outputs/<run2>/config_used.yaml ...]
    python scripts/reconstruction_grid.py plot-contours --config ... [--config ...]

With several runs the plots put them side by side in one figure (scripts/plots/), so they can
be compared directly.
"""
from __future__ import annotations

import argparse
import io
import pickle
import time
from pathlib import Path

import numpy as np
import torch

from sbi1opht import config as config_mod
from sbi1opht import paths, plotting
from sbi1opht.frequency_grid import get_frequency_grid
from sbi1opht.model import SpectralModel
from sbi1opht.simulator import Simulator, resolve_device
from sbi.utils.sbiutils import within_support

# Injected grid: f_peak log-spaced around 2 mHz (roughly the minimum of the PLS curve),
# h^2 Omega_peak every half decade, strictly inside the prior [-13, -9] (injections on its edges
# give posteriors cut by the prior).
DEFAULT_LOG10_F = np.log10(2e-3) + 0.5 * np.arange(-3, 4)       # 0.063 mHz ... 63 mHz
DEFAULT_LOG10_A = np.arange(-9.5, -13.0, -0.5)                   # 10^-9.5 ... 10^-12.5
F_NAME, A_NAME = "log10_f_peak", "log10_A_peak"
# plotting range = outer cell edges of the coarse grid
F_RANGE = (DEFAULT_LOG10_F[0] - 0.25, DEFAULT_LOG10_F[-1] + 0.25)   # 0.036 ... 112 mHz
A_RANGE = (DEFAULT_LOG10_A[-1] - 0.25, DEFAULT_LOG10_A[0] + 0.25)   # 10^-12.75 ... 10^-9.25
# precision levels of the iso-contours [%]
CONTOUR_LEVELS = (2, 5, 10, 15, 25, 50, 75, 100)


def load_posterior(path, device: torch.device):
    """Unpickle a posterior saved on any device onto `device` (CUDA-pickled posteriors work on CPU-only nodes)."""
    original = torch.storage._load_from_bytes
    torch.storage._load_from_bytes = lambda b: torch.load(io.BytesIO(b), map_location=device, weights_only=False)
    try:
        with open(path, "rb") as fh:
            posterior = pickle.load(fh)
    finally:
        torch.storage._load_from_bytes = original
    for obj in (posterior, getattr(posterior, "potential_fn", None)):
        for attr in ("_device", "device"):
            if isinstance(getattr(obj, attr, None), (str, torch.device)):
                setattr(obj, attr, str(device))
    return posterior


def hdi(samples: np.ndarray, prob: float = 0.95) -> np.ndarray:
    """Shortest interval containing a fraction `prob` of the samples, along the last axis: [..., (lo, hi)]."""
    x = np.sort(samples, axis=-1)
    n = x.shape[-1]
    n_in = int(np.ceil(prob * n))
    i = np.argmin(x[..., n_in - 1:] - x[..., : n - n_in + 1], axis=-1)[..., None]
    return np.concatenate([np.take_along_axis(x, i, -1), np.take_along_axis(x, i + n_in - 1, -1)], axis=-1)


@torch.no_grad()
def sample_within_prior(posterior, x: torch.Tensor, n_samples: int) -> torch.Tensor:
    """`n_samples` posterior samples for each row of `x`: [len(x), n_samples, dim].

    Same result as calling posterior.sample((n_samples,), x=x_k) for every row: the flow is
    sampled and draws outside the prior support are rejected and redrawn, but all rows go
    through the flow together.
    """
    flow, prior = posterior.posterior_estimator, posterior.prior
    n_x = x.shape[0]
    kept = [[] for _ in range(n_x)]
    n_kept = np.zeros(n_x, dtype=int)
    todo, n_draw = np.arange(n_x), n_samples
    for _ in range(1000):
        s = flow.sample(n_draw, context=x[todo])                       # [len(todo), n_draw, dim]
        ok = within_support(prior, s.reshape(-1, s.shape[-1])).reshape(s.shape[:2])
        for j, k in enumerate(todo):
            kept[k].append(s[j][ok[j]])
            n_kept[k] += int(ok[j].sum())
        todo = np.flatnonzero(n_kept < n_samples)
        if not len(todo):
            return torch.stack([torch.cat(k)[:n_samples] for k in kept])
        acceptance = max(n_kept[todo].sum() / (n_draw * (_ + 1) * len(todo)), 1e-3)
        n_draw = int(min(20 * n_samples, 1.2 * (n_samples - n_kept[todo].min()) / acceptance + 100))
    raise RuntimeError("prior-support acceptance too low to collect the posterior samples")


def _result_path(config, grid: str = "coarse"):
    name = "precision_grid.npz" if grid == "coarse" else f"precision_{grid}.npz"
    return paths.OUTPUTS_DIR / config.run_name / "reconstruction" / name


def cmd_compute(args):
    t_start = time.perf_counter()
    if args.threads:
        torch.set_num_threads(args.threads)
    config = config_mod.load_config(args.config)
    model = SpectralModel.from_config(config)
    names = model.param_names
    if config.template.parametrization != "peak" or config.training.num_rounds != 1:
        raise ValueError("needs an amortized (1-round) run in the peak parametrization")
    device = resolve_device(config.simulator.device)
    simulator = Simulator(config, model, get_frequency_grid(config), device=device)
    simulator.show_progress = False
    run_dir = paths.OUTPUTS_DIR / config.run_name
    posterior = load_posterior(run_dir / "posteriors" / f"posterior_round{config.training.num_rounds - 1}.pkl", device)
    t_setup = time.perf_counter() - t_start

    if args.grid == "dense":
        n_f = int(round((F_RANGE[1] - F_RANGE[0]) / args.step)) + 1
        n_a = int(round((A_RANGE[1] - A_RANGE[0]) / args.step)) + 1
        log10_f, log10_a = np.linspace(*F_RANGE, n_f), np.linspace(*A_RANGE, n_a)[::-1]
    else:
        log10_f, log10_a = np.asarray(args.log10_f, float), np.asarray(args.log10_a, float)
    for name, values in ((F_NAME, log10_f), (A_NAME, log10_a)):
        spec = config.priors[name]
        if values.min() < spec["low"] or values.max() > spec["high"]:
            raise ValueError(f"injected {name} {values} outside the prior [{spec['low']}, {spec['high']}]")
    n_a, n_f, n_r = len(log10_a), len(log10_f), args.n_realizations

    # theta for every (A, f, realization): fiducials everywhere except the two peak parameters
    theta = np.tile(np.array([float(config.fiducials[n]) for n in names]), (n_a, n_f, n_r, 1))
    theta[..., names.index(F_NAME)] = log10_f[None, :, None]
    theta[..., names.index(A_NAME)] = log10_a[:, None, None]
    theta = torch.as_tensor(theta.reshape(-1, len(names)), dtype=torch.float32)

    t0 = time.perf_counter()
    generator = torch.Generator(device=device).manual_seed(args.seed)
    x = simulator(theta, generator=generator)
    if device.type == "cuda":
        torch.cuda.synchronize()
    t_sim = time.perf_counter() - t0

    i_f, i_a = names.index(F_NAME), names.index(A_NAME)
    n_post = theta.shape[0]
    hdi_f, hdi_a = np.empty((n_post, 2)), np.empty((n_post, 2))
    med = np.empty((n_post, 2))
    posterior.posterior_estimator.eval()
    torch.manual_seed(args.seed)
    t0, next_report = time.perf_counter(), n_post // 10
    for k in range(0, n_post, args.batch):
        s = sample_within_prior(posterior, x[k:k + args.batch].to(device), args.n_samples).cpu().double().numpy()
        f_lin, a_lin = 10.0 ** s[..., i_f], 10.0 ** s[..., i_a]   # eq. (13) is defined on the linear parameters
        sl = slice(k, k + len(s))
        hdi_f[sl], hdi_a[sl] = hdi(f_lin), hdi(a_lin)
        med[sl] = np.stack([np.median(f_lin, -1), np.median(a_lin, -1)], -1)
        if k + len(s) >= next_report:
            print(f"  {k + len(s)}/{n_post} posteriors ({time.perf_counter() - t0:.0f} s)", flush=True)
            next_report += n_post // 10
    t_sample = time.perf_counter() - t0

    shape = (n_a, n_f, n_r)
    f_inj, a_inj = 10.0 ** log10_f, 10.0 ** log10_a
    delta_f = 100 * (hdi_f[:, 1] - hdi_f[:, 0]).reshape(shape) / f_inj[None, :, None]
    delta_a = 100 * (hdi_a[:, 1] - hdi_a[:, 0]).reshape(shape) / a_inj[:, None, None]
    t_total = time.perf_counter() - t_start

    out = _result_path(config, args.grid)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        out,
        run_name=config.run_name, foregrounds=np.array(config.foregrounds, dtype=str),
        noise_model=config.simulator.noise_model,
        log10_f_inj=log10_f, log10_A_inj=log10_a,                     # axes: [A, f, realization]
        delta_f_peak=delta_f, delta_A_peak=delta_a,                    # eq. (13) of arXiv:2607.15219, in %
        hdi_f_peak=hdi_f.reshape(*shape, 2), hdi_A_peak=hdi_a.reshape(*shape, 2),   # linear [lo, hi]
        median_f_peak=med[:, 0].reshape(shape), median_A_peak=med[:, 1].reshape(shape),
        grid=args.grid, n_samples=args.n_samples, seed=args.seed, hdi_prob=0.95, device=str(device),
        time_setup_s=t_setup, time_simulation_s=t_sim, time_sampling_s=t_sample, time_total_s=t_total,
    )
    print(f"wrote {out}")
    print(f"timings on {device}: setup {t_setup:.1f} s | simulating {n_post} mocks {t_sim:.1f} s | "
          f"sampling {n_post} posteriors x {args.n_samples} {t_sample:.1f} s ({t_sample / n_post:.2f} s each) | "
          f"total {t_total:.1f} s")


def cmd_plot(args):
    """One figure, one panel per run (side by side), common color scale and colorbar."""
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap, LogNorm

    plotting.apply_paper_style()
    runs = []
    for cfg in args.config:
        config = config_mod.load_config(cfg)
        runs.append((config, dict(np.load(_result_path(config)))))
    stat = np.median if args.stat == "median" else np.mean
    # only the amplitude's precision is plotted (delta_f_peak is stored in the .npz too)
    key, label = "delta_A_peak", r"\delta (h^2\Omega_{\rm peak})"
    vals = [stat(r[key], -1) for _, r in runs]
    norm = LogNorm(min(v.min() for v in vals), max(v.max() for v in vals))
    # one-hue sequential ramp (light = precise, dark = imprecise)
    cmap = LinearSegmentedColormap.from_list("blues", ["#cde2fb", "#86b6ef", "#3987e5", "#1c5cab", "#0d366b"])
    edges = lambda v: np.concatenate([[v[0] - (v[1] - v[0]) / 2], (v[1:] + v[:-1]) / 2, [v[-1] + (v[-1] - v[-2]) / 2]])

    fig, axes = plt.subplots(1, len(runs), figsize=(6.4 * len(runs) + 1.2, 5.6), constrained_layout=True, squeeze=False)
    fig.get_layout_engine().set(wspace=0.12)   # white space between the panels
    axes = axes[0]
    for n, (ax, (config, r), v) in enumerate(zip(axes, runs, vals)):
        lf, la = r["log10_f_inj"], r["log10_A_inj"]
        order = np.argsort(la)
        mesh = ax.pcolormesh(edges(lf), edges(la[order]), v[order], cmap=cmap, norm=norm, edgecolors="white", linewidth=1.5)
        for i, a in enumerate(la):
            for j, f in enumerate(lf):
                x = v[i, j]
                # above 1000% the exact value is meaningless: the amplitude is essentially unconstrained
                txt = f"{x:.1f}" if x < 10 else (f"{x:.0f}" if x < 1e3 else r"$>\!10^3$")
                dark = np.log(x / norm.vmin) / np.log(norm.vmax / norm.vmin) > 0.55
                ax.text(f, a, txt, ha="center", va="center", fontsize=11, color="white" if dark else "#1f1f1e")
        ax.set_xticks(lf, [rf"${10 ** (x + 3):.2g}$" for x in lf])
        ax.set_yticks(la, [rf"$10^{{{x:g}}}$" for x in la] if n == 0 else [])
        ax.set_xlabel(r"$f_{\rm peak}^{\rm inj}\ [\mathrm{mHz}]$")
        if n == 0:
            ax.set_ylabel(r"$h^2\Omega_{\rm peak}^{\rm inj}$")
        ax.set_title("With foregrounds" if len(r["foregrounds"]) else "Without foregrounds", loc="center", fontsize=20, pad=10)
        ax.tick_params(length=0)
        for spine in ax.spines.values():
            spine.set_visible(False)
    cb = fig.colorbar(mesh, ax=list(axes), pad=0.02)
    cb.set_label(rf"${label}\ [\%]$")
    out = Path(__file__).resolve().parent / "plots" / (args.out_name or "reconstruction_precision.pdf") if len(runs) > 1 else \
        paths.OUTPUTS_DIR / runs[0][0].run_name / "plots" / (args.out_name or "reconstruction_precision.pdf")
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    plt.close(fig)
    print(f"wrote {out}")


def cmd_plot_contours(args):
    """Iso-contours of fixed precision delta(h^2 Omega_peak) from the dense grid, one panel per run."""
    import matplotlib.pyplot as plt
    from matplotlib.cm import ScalarMappable
    from matplotlib.colors import LinearSegmentedColormap, LogNorm
    from scipy.ndimage import distance_transform_edt, gaussian_filter

    plotting.apply_paper_style()
    runs = []
    for cfg in args.config:
        config = config_mod.load_config(cfg)
        runs.append((config, dict(np.load(_result_path(config, "dense")))))
    stat = np.median if args.stat == "median" else np.mean
    levels = np.array(sorted(args.levels), float)
    # line colours from the darker half of the coarse plot's blue ramp: precise = lighter, imprecise = darker
    # (a line's colour is its delta on a log scale, read off the colorbar)
    ramp = LinearSegmentedColormap.from_list("blues", ["#3987e5", "#1c5cab", "#0d366b"])
    norm = LogNorm(levels[0], levels[-1])
    colors = [ramp(norm(l)) for l in levels]
    fmt = {np.log10(l): (rf"$10^{{{np.log10(l):g}}}\%$" if l >= 1000 and np.log10(l).is_integer() else rf"${l:g}\%$")
           for l in levels}
    ticks_f, ticks_a = DEFAULT_LOG10_F, DEFAULT_LOG10_A

    fig, axes = plt.subplots(1, len(runs), figsize=(6.0 * len(runs) + 1.2, 5.6), constrained_layout=True, squeeze=False)
    fig.get_layout_engine().set(wspace=0.12)
    axes = axes[0]
    for n, (ax, (config, r)) in enumerate(zip(axes, runs)):
        lf, la = r["log10_f_inj"], r["log10_A_inj"]
        order = np.argsort(la)
        la, z = la[order], np.log10(stat(r["delta_A_peak"], -1))[order]   # [A, f], A ascending
        if args.smooth > 0:   # light smoothing of the realization scatter, in grid points
            z = gaussian_filter(z, args.smooth, mode="nearest")
        # beyond the highest level the amplitude is essentially unconstrained: shade that region
        ax.contourf(lf, la, z, levels=[np.log10(levels[-1]), np.inf], colors=["#ebebe8"])
        cs = ax.contour(lf, la, z, levels=np.log10(levels), colors=colors, linewidths=1.8)
        ax.clabel(cs, fmt=fmt, inline=True, inline_spacing=6, fontsize=12)
        mask = z > np.log10(levels[-1])
        if mask.any():   # label the shaded region at its most interior point
            i, j = np.unravel_index(np.argmax(distance_transform_edt(np.pad(mask, 1))[1:-1, 1:-1]), mask.shape)
            ax.text(lf[j], la[i], r"$>\!$" + fmt[np.log10(levels[-1])], ha="center", va="center", fontsize=13, color="#52524f")
        ax.set_xlim(*F_RANGE)
        ax.set_ylim(*A_RANGE)
        ax.set_xticks(ticks_f, [rf"${10 ** (x + 3):.2g}$" for x in ticks_f])
        ax.set_yticks(ticks_a, [rf"$10^{{{x:g}}}$" for x in ticks_a] if n == 0 else [])
        ax.set_xlabel(r"$f_{\rm peak}^{\rm inj}\ [\mathrm{mHz}]$")
        if n == 0:
            ax.set_ylabel(r"$h^2\Omega_{\rm peak}^{\rm inj}$")
        ax.set_title("With foregrounds" if len(r["foregrounds"]) else "Without foregrounds", loc="center", fontsize=20, pad=10)
    cb = fig.colorbar(ScalarMappable(norm, ramp), ax=list(axes), pad=0.02)
    cb.set_ticks(levels, labels=[f"{l:g}" for l in levels])
    cb.minorticks_off()
    cb.set_label(r"$\delta (h^2\Omega_{\rm peak})\ [\%]$")
    out_name = args.out_name or "reconstruction_precision_contours.pdf"
    out = Path(__file__).resolve().parent / "plots" / out_name if len(runs) > 1 else \
        paths.OUTPUTS_DIR / runs[0][0].run_name / "plots" / out_name
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    plt.close(fig)
    print(f"wrote {out}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("compute", help="Simulate the mock grid, sample the posteriors, store the precisions")
    p.add_argument("--config", required=True, help="outputs/<run>/config_used.yaml of an amortized peak run")
    p.add_argument("--n-realizations", type=int, default=20, help="Mock realizations per grid point (default 20, as in arXiv:2607.15219)")
    p.add_argument("--n-samples", type=int, default=10000, help="Posterior samples per mock (default 10000)")
    p.add_argument("--log10-f", type=float, nargs="+", default=list(DEFAULT_LOG10_F), help="Injected log10 f_peak [Hz]")
    p.add_argument("--log10-a", type=float, nargs="+", default=list(DEFAULT_LOG10_A), help="Injected log10 h^2 Omega_peak")
    p.add_argument("--grid", choices=["coarse", "dense"], default="coarse",
                   help="coarse: the --log10-f x --log10-a grid; dense: regular grid of --step dex over the same plotting range")
    p.add_argument("--step", type=float, default=0.1, help="Spacing of the dense grid in dex (default 0.1)")
    p.add_argument("--batch", type=int, default=40, help="Mocks sampled together through the flow (default 40)")
    p.add_argument("--threads", type=int, default=None, help="torch CPU threads (default: torch's choice)")
    p.add_argument("--seed", type=int, default=0)
    p.set_defaults(func=cmd_compute)
    p = sub.add_parser("plot", help="Plot stored precisions (no recomputation)")
    p.add_argument("--config", required=True, action="append", help="Repeat for several runs: one panel each, side by side, in this order")
    p.add_argument("--stat", choices=["mean", "median"], default="mean", help="Statistic over realizations (default mean)")
    p.add_argument("--out-name", default=None, help="Output filename (default reconstruction_precision.pdf), under scripts/plots/ for several runs, else outputs/<run>/plots/")
    p.set_defaults(func=cmd_plot)
    p = sub.add_parser("plot-contours", help="Iso-precision contours from the dense grid (no recomputation)")
    p.add_argument("--config", required=True, action="append", help="Repeat for several runs: one panel each, side by side, in this order")
    p.add_argument("--stat", choices=["mean", "median"], default="mean", help="Statistic over realizations (default mean)")
    p.add_argument("--levels", type=float, nargs="+", default=list(CONTOUR_LEVELS),
                   help="Precision levels of the contours in %% (default %(default)s); the region above the highest is shaded")
    p.add_argument("--smooth", type=float, default=1.0,
                   help="Gaussian smoothing of log10(delta) in grid points before contouring (default 1; 0 = none)")
    p.add_argument("--out-name", default=None, help="Output filename (default reconstruction_precision_contours.pdf)")
    p.set_defaults(func=cmd_plot_contours)
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
