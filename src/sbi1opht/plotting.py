"""Shared plotting primitives (corner plots, loss curves, signal/noise reconstruction bands).

Factors out what was duplicated across the original notebooks
(`Plots_bubbles.ipynb`, `Plot_signal_slider.ipynb`, ...): the `rc`/LaTeX
styling block (`apply_paper_style`), PLS-curve loading (`load_pls_curve`),
and `getdist`-based corner plotting (`make_corner_plot`) -- plus two
further capabilities: `plot_loss_curves` (reading directly
from `inference.summary` rather than parsing TensorBoard event files -- see
the simplification noted in `sequential_npe.run_sequential_snpe`'s docstring)
and `plot_signal_noise_bands` (a standalone reconstructed-signal-
and-noise figure with credible-interval bands and a PLS overlay -- the
original only ever drew this as a small inset, mutually exclusive with the
MCMC-comparison corner plot).
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Optional, Sequence

import matplotlib.pyplot as plt
import numpy as np
import torch
from getdist import MCSamples, plots
from matplotlib import rc

from . import constants, noise

_CENTRAL_STATISTICS = {
    "median": lambda x: np.median(x, axis=0),
    "mean": lambda x: np.mean(x, axis=0),
}


def apply_paper_style() -> None:
    """Apply the LaTeX/serif `rc` styling duplicated across every original notebook.

    Tries `usetex=True` against the user's local TeX install -- added to
    `PATH` if present, generalizing the notebooks' hard-coded
    `~/texlive/2025/bin/x86_64-linux` prefix to "if it exists" so this
    doesn't break on other machines -- and falls back to a plain serif
    `mathtext` style if rendering a test label raises (no usable TeX
    install: a failure mode the original notebooks didn't guard against).
    """
    texlive_bin = Path.home() / "texlive" / "2025" / "bin" / "x86_64-linux"
    if texlive_bin.is_dir() and str(texlive_bin) not in os.environ["PATH"]:
        os.environ["PATH"] = f"{texlive_bin}:{os.environ['PATH']}"

    try:
        rc("text", usetex=True)
        rc("font", family="serif", serif=["cmr10"])
        plt.rcParams["text.latex.preamble"] = r"\usepackage{amsmath}"
        plt.rcParams["axes.formatter.use_mathtext"] = True
        fig, ax = plt.subplots()
        ax.set_xlabel(r"$\log_{10} \alpha$")
        fig.canvas.draw()
        plt.close(fig)
    except Exception:
        plt.close("all")
        rc("text", usetex=False)
        rc("font", family="serif")

    plt.rcParams.update({
        "figure.autolayout": True,
        "figure.figsize": (6, 5),
        "axes.labelsize": 20,
        "axes.titlesize": 20,
        "axes.linewidth": 1.5,
        "axes.labelpad": 10,
        "axes.titlepad": 15,
        "xtick.labelsize": 16,
        "ytick.labelsize": 16,
        "legend.fontsize": 16,
        "legend.frameon": False,
        "lines.linewidth": 2,
    })


def load_pls_curve(path) -> tuple[np.ndarray, np.ndarray]:
    """Load a power-law-sensitivity `.dat` curve as linear-scale `(f, Omega_GW h^2)` arrays.

    Replicates `Plots_bubbles.ipynb`'s `(10**pls[:,0][15:], 10**pls[:,1][15:])`:
    the file stores `log10(f)`/`log10(Omega)` columns, and the first 15 rows
    sit below LISA's sensitive band -- left in they'd dominate the plotted
    y-range with a near-vertical low-frequency tail.
    """
    pls = np.genfromtxt(path)
    return 10.0 ** pls[:, 0][15:], 10.0 ** pls[:, 1][15:]


def _weighted_credible_range(sample_sets, param_idx, *, pct=0.5, pad_frac=0.5):
    """Padded weighted-percentile display range for one parameter, pooled over `sample_sets`.

    Used for unbounded (normal-prior) parameters in `make_corner_plot`: getdist's
    auto-determined axis range is driven by the full sample extent, which for
    Nautilus/nested-sampling output is inflated by a long tail of very-low-weight
    samples (e.g. observed for `A`: raw extent ~[1.2, 5.6] vs. a weighted
    posterior std of ~0.01) -- so the displayed range ends up far wider than the
    credible region. Pooling the `[pct, 100 - pct]` weighted percentile across
    every sample set and padding by `pad_frac` of its width gives a tight range
    that still comfortably contains every set's contours.
    """
    values, weights = [], []
    for s in sample_sets:
        v = np.asarray(s["samples"])[:, param_idx]
        w = s.get("weights")
        values.append(v)
        weights.append(np.ones(len(v)) if w is None else np.asarray(w))
    values = np.concatenate(values)
    weights = np.concatenate(weights)

    order = np.argsort(values)
    values, weights = values[order], weights[order]
    cum_weights = np.cumsum(weights) - 0.5 * weights
    cum_weights /= weights.sum()
    lo, hi = np.interp([pct / 100.0, 1.0 - pct / 100.0], cum_weights, values)

    pad = pad_frac * (hi - lo)
    return lo - pad, hi + pad


def make_corner_plot(
    sample_sets: Sequence[dict],
    *,
    names: Sequence[str],
    labels: Sequence[str],
    ranges: Sequence[tuple[Optional[float], Optional[float]]],
    plot_limits: Optional[dict[str, tuple[float, float]]] = None,
    fiducials: Optional[Sequence[float]] = None,
    legend_loc=(0.6, 0.8),
    out_path: Optional[Path] = None,
):
    """`getdist` triangle/corner plot over one or more sample sets.

    Near-verbatim port of `Plots_bubbles.ipynb` cell 20's `g.triangle_plot`
    call (plotter settings, fiducial markers, spine widths all preserved) --
    generalized from its hard-coded SBI-vs-MCMC pair to an arbitrary list of
    `sample_sets`, each `{"label": str, "samples": (N, n_params) array,
    "weights": optional (N,) array, "color": str}`. One element draws a bare
    posterior corner plot; two draw an overlay (e.g. `--compare-mcmc`); the
    same helper serves both with no code change.

    `names`/`labels`/`ranges`/`fiducials`: ordered as
    `prior.prior_param_names(template)` (the template's signal parameters,
    then `["P", "A"]`) -- driven generically by `template.param_names`/
    `.param_labels` plus the fixed noise-parameter pair, so a new template
    needs no changes here.

    `plot_limits`: optional `{param_name: (lo, hi)}` overriding the axis
    display bounds for individual parameters. Only affects the axis range
    shown in the plot (`triangle_plot`'s `param_limits`); `MCSamples(ranges=)`
    always receives the prior-support bounds from `ranges` unchanged, so the
    KDE estimation is never distorted by a zoomed display window.
    """
    g = plots.get_subplot_plotter()
    g.settings.legend_fontsize = 22
    g.settings.axes_fontsize = 16
    g.settings.lab_fontsize = 18
    g.settings.title_limit_fontsize = 18
    g.settings.figure_legend_frame = False
    g.settings.linewidth_contour = 2.0
    g.settings.num_plot_contours = 2  # 68% and 95%

    mc_samples = [
        MCSamples(
            samples=np.asarray(s["samples"]),
            weights=s.get("weights"),
            names=names,
            labels=labels,
            ranges=ranges,
        )
        for s in sample_sets
    ]
    colors = [s.get("color", "blue") for s in sample_sets]
    param_limits = {name: r for name, r in zip(names, ranges) if r[0] is not None and r[1] is not None}
    for idx, (name, r) in enumerate(zip(names, ranges)):
        if r[0] is None and r[1] is None:
            param_limits[name] = _weighted_credible_range(sample_sets, idx)
    if plot_limits:
        param_limits.update(plot_limits)
    g.triangle_plot(
        mc_samples,
        legend_labels=[s["label"] for s in sample_sets],
        legend_loc=legend_loc,
        filled=[False] * len(mc_samples),
        line_args=[{"color": c, "lw": 2.0} for c in colors],
        contour_colors=colors,
        contour_args=[{"lw": 2.0} for _ in colors],
        param_limits=param_limits,
        markers=list(fiducials) if fiducials is not None else None,
        marker_args={"color": "red", "lw": 1.2, "ls": "-"},
    )
    for row in g.subplots:
        for ax in row:
            if ax is not None:
                for spine in ax.spines.values():
                    spine.set_linewidth(1.5)

    if out_path is not None:
        g.export(str(out_path))
    return g


def plot_loss_curves(summary: dict, *, rounds: Optional[Sequence[int]] = None, out_path: Optional[Path] = None):
    """Per-round training/validation loss curves, read straight from `inference.summary`.

    `summary["epochs_trained"]` holds one entry per round trained so far;
    `summary["training_log_probs"]`/`["validation_log_probs"]` are the
    *concatenation* of every round's per-epoch log-probs in training order --
    splitting at the cumulative `epochs_trained` boundaries recovers each
    round's curve with no extra bookkeeping. This is the simplification
    surfaced while writing `sequential_npe.py`: `inference.summary` is a
    plain picklable dict already accumulated across every round, so there is
    no need to parse TensorBoard event files (the approach the original plan
    called for) -- just unpickle `posteriors/inference_round{k}.pkl` and read
    `.summary` (`sequential_npe.load_inference_checkpoint`).

    `rounds` (default `None` -- every round) restricts which round indices
    get drawn, e.g. `[4]` for "last round only"; the x-axis stays the
    cumulative epoch index (and labels/colors stay keyed to the *actual*
    round number) regardless of the subset, so a single-round plot still
    shows where in the full training history those epochs fall.

    Plots `loss = -log_prob` (sbi trains by maximizing log-prob; negating
    matches the conventional "loss decreases during training" framing), one
    color per round, solid for training and dashed for validation.
    """
    epochs_trained = summary["epochs_trained"]
    try:
        train_loss = np.asarray(summary["training_loss"])
        val_loss = np.asarray(summary["validation_loss"])
    except KeyError:
        train_loss = -np.asarray(summary["training_log_probs"])
        val_loss = -np.asarray(summary["validation_log_probs"])
    starts = np.cumsum([0, *epochs_trained[:-1]])

    if rounds is None:
        rounds = range(len(epochs_trained))

    fig, ax = plt.subplots()
    cmap = plt.get_cmap("viridis")
    for k in rounds:
        n_epochs = epochs_trained[k]
        start = starts[k]
        epoch_idx = np.arange(start, start + n_epochs)
        color = cmap(k / max(len(epochs_trained) - 1, 1))
        ax.plot(epoch_idx, train_loss[start : start + n_epochs], color=color, ls="-", label=f"round {k} (train)")
        ax.plot(epoch_idx, val_loss[start : start + n_epochs], color=color, ls="--", label=f"round {k} (val)")

    ax.set_xlabel("epoch (cumulative across rounds)")
    ax.set_ylabel(r"loss $= -\log \hat{p}(\theta \mid x)$")
    ax.legend(ncol=2, fontsize=10)
    if out_path is not None:
        fig.savefig(out_path)
    return fig


def plot_signal_noise_bands(
    f,
    template,
    posterior_samples,
    fiducial_theta,
    *,
    pls_curve: Optional[tuple[np.ndarray, np.ndarray]] = None,
    central_statistic: str = "median",
    credible_intervals: Sequence[float] = (0.68, 0.95),
    n_theta_draws: int = 5000,
    out_path: Optional[Path] = None,
):
    """Standalone reconstructed-signal-and-noise figure with PLS overlay.

    A capability beyond `Plots_bubbles.ipynb`, which only
    ever drew this as a small corner-plot inset and only when
    `show_mcmc_comparison = False` -- `show_reconstructed_signal` and
    `show_mcmc_comparison` were mutually exclusive ("to avoid very crowded
    plots"). Here it is a full standalone figure, usable alongside any
    corner plot, MCMC-overlaid or not.

    For both `Omega_GW` (signal) and `Omega_noise^AA` (noise): thins
    `posterior_samples` to `n_theta_draws` rows, evaluates the spectrum for
    *all* of them in one batched, vectorized call (`template.omega_gw` /
    `noise.Omega_noiseh2_AA` both broadcast a `(n_draws, 1)` parameter batch
    against the `(n_freq,)` grid -- a speed/clarity improvement over the
    original's per-draw Python loop with `tqdm`), then plots the
    `central_statistic` curve ("median", matching the original's
    `np.median`; "mean" also selectable via config) plus shaded
    bands at each of `credible_intervals` (default 68%/95%, i.e. the
    16-84 / 2.5-97.5 percentiles -- the original's hard-coded choice), with
    the fiducial (truth) curve overlaid as a dotted reference and the PLS
    curve (`load_pls_curve`) for context.

    `posterior_samples`/`fiducial_theta`: `(N, n_params)`/`(n_params,)`,
    columns ordered as `prior.prior_param_names(template)`.
    """
    try:
        central_fn = _CENTRAL_STATISTICS[central_statistic]
    except KeyError:
        raise ValueError(
            f"Unknown central_statistic {central_statistic!r}; expected one of {sorted(_CENTRAL_STATISTICS)}"
        ) from None

    # float64: `Omega_noiseh2_AA`'s intermediate terms underflow to exactly 0 in
    # float32 over a band of mid-range frequencies (same subnormal-underflow
    # issue `simulator.py`'s module docstring documents for the simulator).
    f_t = torch.as_tensor(f, dtype=torch.float64)
    n_sig = len(template.param_names)

    theta_fid = torch.as_tensor(fiducial_theta, dtype=torch.float64).reshape(1, -1)
    Omega_gw_fid = template.omega_gw(f_t, theta_fid[:, :n_sig]).squeeze(0).numpy()
    Omega_noise_fid = (
        noise.Omega_noiseh2_AA(
            f_t, constants.LISA_ARM_LENGTH, constants.SPEED_OF_LIGHT,
            theta_fid[:, n_sig : n_sig + 1], theta_fid[:, n_sig + 1 : n_sig + 2],
        )
        .squeeze(0)
        .numpy()
    )

    samples = np.asarray(posterior_samples)
    if samples.shape[0] > n_theta_draws:
        idx = np.random.default_rng(0).choice(samples.shape[0], size=n_theta_draws, replace=False)
        samples = samples[idx]
    theta = torch.as_tensor(samples, dtype=torch.float64)

    Omega_gw_draws = template.omega_gw(f_t, theta[:, :n_sig]).numpy()
    Omega_noise_draws = noise.Omega_noiseh2_AA(
        f_t, constants.LISA_ARM_LENGTH, constants.SPEED_OF_LIGHT,
        theta[:, n_sig : n_sig + 1], theta[:, n_sig + 1 : n_sig + 2],
    ).numpy()

    f_np = f_t.numpy()
    fig, ax = plt.subplots()
    _plot_reconstruction_band(
        ax, f_np, Omega_gw_draws, Omega_gw_fid, central_fn, central_statistic, credible_intervals,
        band_color="tab:blue", fiducial_color="red", label_stub=r"$\Omega_{\rm GW} h^2$",
    )
    _plot_reconstruction_band(
        ax, f_np, Omega_noise_draws, Omega_noise_fid, central_fn, central_statistic, credible_intervals,
        band_color="tab:orange", fiducial_color="green", label_stub=r"$\Omega_{\rm noise}^{\rm AA} h^2$",
    )
    if pls_curve is not None:
        f_pls, Omega_pls = pls_curve
        ax.loglog(f_pls, Omega_pls, color="black", label="PLS")

    ax.set_xlim(f_np[0], f_np[-1])
    ax.set_xlabel(r"$f / \mathrm{Hz}$")
    ax.set_ylabel(r"$h^2 \Omega$")
    ax.legend(loc="upper center", fontsize=11)
    if out_path is not None:
        fig.savefig(out_path)
    return fig


def _plot_reconstruction_band(
    ax, f, draws, fiducial_curve, central_fn, central_statistic, credible_intervals,
    *, band_color, fiducial_color, label_stub,
):
    """One signal-or-noise band: dotted fiducial + central-statistic curve + nested CI fills.

    Narrower intervals are drawn last (on top, at higher alpha) so they read
    as the "core" of a wider, fainter outer band -- matching the original
    inset's `alpha=0.4` (68%) over `alpha=0.2` (95%) look, generalized to an
    arbitrary number/choice of `credible_intervals`.
    """
    ax.loglog(f, central_fn(draws), color=band_color, label=f"{label_stub} (reconstructed, {central_statistic})")
    ax.loglog(f, fiducial_curve, color=fiducial_color, ls=":", lw=1.5, label=f"{label_stub} (fiducial)")

    intervals_widest_first = sorted(credible_intervals, reverse=True)
    alphas = np.linspace(0.15, 0.4, len(intervals_widest_first))
    for ci, alpha in zip(intervals_widest_first, alphas):
        lower = np.percentile(draws, 100 * (1 - ci) / 2, axis=0)
        upper = np.percentile(draws, 100 * (1 + ci) / 2, axis=0)
        ax.fill_between(f, lower, upper, alpha=float(alpha), color=band_color)
