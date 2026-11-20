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
from scipy import stats


_CENTRAL_STATISTICS = {
    "median": lambda x: np.median(x, axis=0),
    "mean": lambda x: np.mean(x, axis=0),
}

# One color per foreground (band, central curve, and fiducial alike), chosen
# to stay distinct from the signal (tab:blue/red), noise (tab:orange/green)
# and PLS (black) styling of `plot_signal_noise_bands`.
FOREGROUND_COLORS = {
    "WD": "tab:purple",
    "SOBHB": "tab:cyan",
    "ExWD": "tab:pink",
    "EMRI": "tab:olive",
    "MBHB": "tab:gray",
}


def apply_paper_style() -> None:
    """Apply the LaTeX/serif `rc` styling duplicated across every original notebook.

    Tries `usetex=True` against the user's local TeX install -- the newest
    `~/texlive/<year>/bin/x86_64-linux`, added to `PATH` if present,
    generalizing the notebooks' hard-coded `~/texlive/2025/...` prefix so
    this doesn't break on other machines or TeX Live releases -- and falls
    back to a plain serif `mathtext` style if rendering a test label raises
    (no usable TeX install: a failure mode the original notebooks didn't
    guard against).
    """
    texlive_bins = sorted((Path.home() / "texlive").glob("[0-9][0-9][0-9][0-9]/bin/x86_64-linux"))
    if texlive_bins and str(texlive_bins[-1]) not in os.environ["PATH"]:
        os.environ["PATH"] = f"{texlive_bins[-1]}:{os.environ['PATH']}"

    try:
        rc("text", usetex=True)
        rc("font", family="serif", serif=["cmr10"])
        plt.rcParams["text.latex.preamble"] = r"\usepackage{amsmath}"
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
    lo, hi = _weighted_quantiles(np.concatenate(values), np.concatenate(weights), [pct / 100.0, 1.0 - pct / 100.0])

    pad = pad_frac * (hi - lo)
    return lo - pad, hi + pad


def _weighted_quantiles(values, weights, qs):
    order = np.argsort(values)
    values, weights = values[order], weights[order]
    cum_weights = np.cumsum(weights) - 0.5 * weights
    cum_weights /= weights.sum()
    return np.interp(qs, cum_weights, values)


def drop_outliers(samples, weights=None, *, names=None, label="samples", pct=0.5, width_factor=1.0, max_frac=0.01):
    """Remove far, isolated samples that would distort getdist's density estimates.

    getdist picks its kernel smoothing width from each parameter's sample
    spread, so a handful of samples far from the bulk inflates every contour
    of that parameter. For example, 0.2% of an SBI posterior's `P` samples
    landed at 5-25 against a bulk of 15.05 +- 0.02, which made the 2D
    contours about as wide as the outliers' spread. Per parameter, a sample
    counts as an outlier when it lies more than `width_factor` times the
    central range `[pct, 100 - pct]` percentiles beyond either end of that
    range. Samples that are outliers in any parameter are dropped, but only
    if together they carry less than `max_frac` of the total weight;
    otherwise the far samples are a real feature of the posterior and
    everything is kept (with a warning).

    Returns `(samples, weights)` with the outliers removed (`weights` stays
    `None` if it was `None`) and prints what it removed.
    """
    samples = np.asarray(samples)
    w = np.ones(len(samples)) if weights is None else np.asarray(weights, dtype=float)
    names = list(names) if names is not None else [str(i) for i in range(samples.shape[1])]
    outlier = np.zeros(len(samples), dtype=bool)
    per_param = {}
    for idx, name in enumerate(names):
        v = samples[:, idx]
        lo, hi = _weighted_quantiles(v, w, [pct / 100.0, 1.0 - pct / 100.0])
        margin = width_factor * (hi - lo)
        far = (v < lo - margin) | (v > hi + margin)
        if far.any():
            per_param[name] = int(far.sum())
            outlier |= far
    if not outlier.any():
        return samples, weights
    frac = w[outlier].sum() / w.sum()
    detail = ", ".join(f"{n} ({k})" for n, k in per_param.items())
    if frac >= max_frac:
        print(f"--- {label}: {outlier.sum()} far samples ({100 * frac:.2f}% of weight) in {detail}: "
              f"above the {100 * max_frac:g}% outlier cap, kept ---")
        return samples, weights
    print(f"--- {label}: dropped {outlier.sum()} of {len(samples)} samples ({100 * frac:.3f}% of weight) "
          f"as outliers in {detail} ---")
    keep = ~outlier
    return samples[keep], (None if weights is None else np.asarray(weights)[keep])


def make_corner_plot(
    sample_sets: Sequence[dict],
    *,
    names: Sequence[str],
    labels: Sequence[str],
    ranges: Sequence[tuple[Optional[float], Optional[float]]],
    fiducials: Optional[Sequence[float]] = None,
    limits: Optional[Sequence[Optional[tuple[float, float]]]] = None,
    inset_text: Optional[str] = None,
    legend_loc=(0.6, 0.8),
    drop_far_outliers: bool = True,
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

    `names`/`labels`/`ranges`/`fiducials`: ordered as `model.param_names`
    (the template's signal parameters, then each active foreground's, then
    `["P", "A"]`) -- driven generically by `SpectralModel.param_names`/
    `.param_labels`, so a new template or foreground needs no changes here.
    A `None` fiducial draws no marker for that parameter (e.g. derived
    parameters without a known true value). `limits`, if given, fixes each
    axis range (`None` entries fall back to the automatic choice below).
    `inset_text` (e.g. a LaTeX `tabular`) is written in the empty upper-right
    triangle, below the legend. `drop_far_outliers` (default on) first removes,
    from each set, the rare samples far from the bulk that would otherwise
    inflate getdist's smoothing (see `drop_outliers`).
    """
    if drop_far_outliers:
        cleaned = []
        for s in sample_sets:
            samples, weights = drop_outliers(s["samples"], s.get("weights"), names=names, label=s["label"])
            cleaned.append({**s, "samples": samples, "weights": weights})
        sample_sets = cleaned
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
    param_limits = {}
    for idx, (name, r) in enumerate(zip(names, ranges)):
        credible = _weighted_credible_range(sample_sets, idx)
        if r[0] is None and r[1] is None:
            param_limits[name] = credible
        elif r[0] is not None and r[1] is not None:
            # A bounded (uniform) prior's full range, unless the posterior is far
            # narrower -- e.g. a peak parameter, ~0.03 dex wide in a 4-dex box --
            # in which case zoom in (never past the prior edges).
            zoom = credible[1] - credible[0] < 0.25 * (r[1] - r[0])
            param_limits[name] = (max(r[0], credible[0]), min(r[1], credible[1])) if zoom else r
        if limits is not None and limits[idx] is not None:
            param_limits[name] = limits[idx]
    g.triangle_plot(
        mc_samples,
        legend_labels=[s["label"] for s in sample_sets],
        legend_loc=legend_loc,
        filled=[False] * len(mc_samples),
        line_args=[{"color": c, "lw": 2.0} for c in colors],
        contour_colors=colors,
        contour_args=[{"lw": 2.0} for _ in colors],
        param_limits=param_limits,
        markers=None if fiducials is None else {n: v for n, v in zip(names, fiducials) if v is not None},
        marker_args={"color": "red", "lw": 1.2, "ls": "-"},
    )
    for row in g.subplots:
        for ax in row:
            if ax is not None:
                for spine in ax.spines.values():
                    spine.set_linewidth(1.5)
    # getdist scales `legend_fontsize` down with the number of subplots, which
    # leaves the figure legend tiny on a 7+ parameter triangle; size it directly.
    if g.legend is not None:
        for text in g.legend.get_texts():
            text.set_fontsize(28)
        for line in g.legend.get_lines():
            line.set_linewidth(4.0)

    if inset_text is not None:
        g.fig.text(0.62, 0.66, inset_text, ha="left", va="top", fontsize=20)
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
    model,
    posterior_samples,
    fiducial_theta,
    *,
    pls_curve: Optional[tuple[np.ndarray, np.ndarray]] = None,
    central_statistic: str = "median",
    credible_intervals: Sequence[float] = (0.68, 0.95),
    n_theta_draws: int = 5000,
    out_path: Optional[Path] = None,
):
    """Standalone reconstructed-signal, -foreground, and -noise figure with PLS overlay.

    A capability beyond `Plots_bubbles.ipynb`, which only
    ever drew this as a small corner-plot inset and only when
    `show_mcmc_comparison = False` -- `show_reconstructed_signal` and
    `show_mcmc_comparison` were mutually exclusive ("to avoid very crowded
    plots"). Here it is a full standalone figure, usable alongside any
    corner plot, MCMC-overlaid or not.

    For `Omega_GW` (signal), every foreground with free parameters, and
    `Omega_noise^AA` (noise): thins `posterior_samples` to `n_theta_draws`
    rows, evaluates the spectrum for *all* of them in one batched, vectorized
    call (`model.omega_signal`/`omega_foregrounds`/`omega_noise` all broadcast
    a `(n_draws, n_params)` batch against the `(n_freq,)` grid -- a
    speed/clarity improvement over the original's per-draw Python loop with
    `tqdm`), then plots the `central_statistic` curve ("median", matching the
    original's `np.median`; "mean" also selectable via config) plus shaded
    bands at each of `credible_intervals` (default 68%/95%, i.e. the
    16-84 / 2.5-97.5 percentiles -- the original's hard-coded choice), with
    the fiducial (truth) curve overlaid as a dotted reference and the PLS
    curve (`load_pls_curve`) for context. A fixed foreground (no free
    parameters, e.g. "MBHB") has nothing to reconstruct and is drawn as a
    single solid line. Foregrounds use one color each (`FOREGROUND_COLORS`).
    Legend entries label the central curves only (e.g. just
    `Omega_GW h^2`): every dotted curve is understood to be a fiducial.

    `posterior_samples=None` draws only the fiducial (injected) curves -- a
    pre-run sanity check of what the mock observation is built from.

    The y-range is set by the signal, noise, and PLS curves alone: the
    foregrounds' exponential cutoffs (galactic/extragalactic WDs) reach
    ~1e-300 inside the grid and would otherwise stretch a log axis over
    hundreds of decades.

    `posterior_samples`/`fiducial_theta`: `(N, n_params)`/`(n_params,)`,
    columns ordered as `model.param_names`.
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
    theta_fid = torch.as_tensor(fiducial_theta, dtype=torch.float64).reshape(1, -1)
    fid = {key: curve[0] for key, curve in _spectral_components(model, f_t, theta_fid).items()}

    draws = None
    if posterior_samples is not None:
        samples = np.asarray(posterior_samples)
        if samples.shape[0] > n_theta_draws:
            idx = np.random.default_rng(0).choice(samples.shape[0], size=n_theta_draws, replace=False)
            samples = samples[idx]
        draws = _spectral_components(model, f_t, torch.as_tensor(samples, dtype=torch.float64))

    def component(ax, key, **style):
        if draws is None:
            ax.loglog(f_np, fid[key], color=style["fiducial_color"], ls=":", lw=1.5, label=style["label_stub"])
        else:
            _plot_reconstruction_band(
                ax, f_np, draws[key], fid[key], central_fn, credible_intervals, **style,
            )

    f_np = f_t.numpy()
    fig, ax = plt.subplots()
    component(ax, "signal", band_color="tab:blue", fiducial_color="red", label_stub=r"$\Omega_{\rm GW} h^2$")
    component(
        ax, "noise", band_color="tab:orange", fiducial_color="green", label_stub=r"$\Omega_{\rm noise}^{\rm AA} h^2$",
    )
    if pls_curve is not None:
        f_pls, Omega_pls = pls_curve
        ax.loglog(f_pls, Omega_pls, color="black", label="PLS")

    ax.set_xlim(f_np[0], f_np[-1])
    ylim = ax.get_ylim()
    for fg in model.foregrounds:
        color = FOREGROUND_COLORS.get(fg.name, "tab:brown")
        if not fg.param_names:
            ax.loglog(f_np, fid[fg.name], color=color, label=f"{fg.display_name} (fixed)")
            continue
        component(
            ax, fg.name, band_color=color, fiducial_color=color, label_stub=fg.display_name,
        )
    ax.set_ylim(*ylim)

    ax.set_xlabel(r"$f / \mathrm{Hz}$")
    ax.set_ylabel(r"$h^2 \Omega$")
    ax.legend(loc="upper center", fontsize=12, ncol=2)
    if out_path is not None:
        fig.savefig(out_path)
    return fig


def _spectral_components(model, f_t, theta):
    """`{"signal", <each foreground name>, "noise": (N, n_freq) array}` for a `(N, n_params)` float64 `theta`."""
    components = {"signal": model.omega_signal(f_t, theta).numpy()}
    components.update({name: omega.numpy() for name, omega in model.omega_foregrounds(f_t, theta).items()})
    components["noise"] = model.omega_noise(f_t, theta, "AA").numpy()
    return components


def _plot_reconstruction_band(
    ax, f, draws, fiducial_curve, central_fn, credible_intervals,
    *, band_color, fiducial_color, label_stub,
):
    """One signal, foreground, or noise band: dotted fiducial + central-statistic curve + nested CI fills.

    Narrower intervals are drawn last (on top, at higher alpha) so they read
    as the "core" of a wider, fainter outer band -- matching the original
    inset's `alpha=0.4` (68%) over `alpha=0.2` (95%) look, generalized to an
    arbitrary number/choice of `credible_intervals`.
    """
    ax.loglog(f, central_fn(draws), color=band_color, label=label_stub)

    intervals_widest_first = sorted(credible_intervals, reverse=True)
    alphas = np.linspace(0.15, 0.4, len(intervals_widest_first))
    for ci, alpha in zip(intervals_widest_first, alphas):
        lower = np.percentile(draws, 100 * (1 - ci) / 2, axis=0)
        upper = np.percentile(draws, 100 * (1 + ci) / 2, axis=0)
        ax.fill_between(f, lower, upper, alpha=float(alpha), color=band_color)

    # Plotted last so the fiducial (truth) curve renders on top of the
    # reconstructed central curve and CI fills, not hidden behind them.
    # Unlabelled: dotted curves are understood to be the fiducials.
    ax.loglog(f, fiducial_curve, color=fiducial_color, ls=":", lw=1.5)


def compute_coverage(
    ranks: np.ndarray, num_posterior_samples: int, levels: np.ndarray, *, band_level: float = 0.6827,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Empirical coverage + Jeffreys band, per parameter, over a grid of nominal credible `levels`.

    `ranks`: `(N, n_params)` int array from `sbi.analysis.run_sbc(..., reduce_fns="marginals")`
    -- the count of posterior samples below the true `theta` value, per 1D
    marginal, for each of `N` calibration (theta, x) trials drawn from the
    prior. Dividing by `num_posterior_samples` gives the probability-integral-
    transform (PIT) value in `[0, 1]`: uniform iff the posterior is calibrated
    (Talts et al. 2018, the same statistic underlying the "coverage test"
    z-z/percentile-percentile plots of arXiv:2309.08430 Appendix C and
    arXiv:2403.14750 Appendix B).

    For each nominal credible level `z` in `levels`, the empirical coverage
    `EC(z)` is the fraction of trials whose PIT falls inside the central
    `[(1-z)/2, (1+z)/2]` interval -- i.e. whether that trial's z-credible
    region would have contained the true value. `EC(z) == z` for every `z`
    means perfect calibration; `EC > z` is conservative (intervals too wide),
    `EC < z` is overconfident (intervals too narrow).

    The Jeffreys band follows arXiv:2111.08030's footnote 8 (the methodology
    arXiv:2403.14750 Appendix B cites): with `N` trials, the number covered
    at a given level is Binomial(N, EC(z)), and the Jeffreys interval -- the
    `band_level`-central interval of the Beta(N - k + 1/2, k + 1/2) posterior
    under Jeffreys' prior, `k` here the number of *uncovered* trials -- gives
    a well-behaved (non-degenerate at k=0 or k=N) confidence interval on that
    binomial proportion. Equivalently (our `k` below counts *covered*
    trials): Beta(k + 1/2, N - k + 1/2). `band_level=0.6827` (1-sigma)
    matches that footnote's "68.27% central interval" default. Same
    convention (and the k=0/k=N edge-case clipping below) as `swyft`'s
    `plot.mass._get_jefferys_interval` (a TMNRE package, cross-checked as a
    second reference implementation of the same Brown-Cai-DasGupta interval).
    """
    pit = ranks / num_posterior_samples
    n = pit.shape[0]
    lo_q, hi_q = (1.0 - band_level) / 2.0, (1.0 + band_level) / 2.0
    empirical = np.empty((len(levels), pit.shape[1]))
    lower = np.empty_like(empirical)
    upper = np.empty_like(empirical)
    for i, level in enumerate(levels):
        lo, hi = 0.5 - level / 2, 0.5 + level / 2
        k = ((pit >= lo) & (pit <= hi)).sum(axis=0)
        empirical[i] = k / n
        lower[i] = np.where(k > 0, stats.beta.ppf(lo_q, k + 0.5, n - k + 0.5), 0.0)
        upper[i] = np.where(k < n, stats.beta.ppf(hi_q, k + 0.5, n - k + 0.5), 1.0)
    return empirical, lower, upper


def _prob_to_z(p: np.ndarray) -> np.ndarray:
    """Two-sided Gaussian credible-mass `p` -> its `z_p` score: `p = erf(z_p / sqrt(2))`.

    The inverse of arXiv:2403.14750 Appendix B's defining relation
    `p/100 = (1/sqrt(2*pi)) int_{-z_p}^{z_p} exp(-z^2/2) dz` -- i.e.
    `z_p = Phi^{-1}((1+p)/2)`, chosen so `z_p = (1, 2, 3)` land exactly on the
    usual `(1, 2, 3)sigma` credible masses `p = (0.6827, 0.9545, 0.9973)`.
    """
    return stats.norm.ppf((1.0 + p) / 2.0)


def plot_coverage(
    ranks: np.ndarray,
    num_posterior_samples: int,
    *,
    names: Sequence[str],
    labels: Sequence[str],
    z_max: float = 3.5,
    n_levels: int = 201,
    max_panels_per_row: int = 5,
    out_path: Optional[Path] = None,
):
    """One z-z panel per parameter: nominal credibility vs. empirical coverage, both in `z_p` units.

    `ranks`: `(N, n_params)`, see `compute_coverage`. A bare probability-
    probability plot (nominal/empirical credible level in `[0, 1]`) crowds
    the diagnostically important 2/3-sigma region into the last percent of
    the axis; re-expressing both axes via `_prob_to_z` (arXiv:2403.14750
    Appendix B's `z_p`) spreads it out instead, with `z_p = (1, 2, 3)`
    landing exactly at the usual sigma levels.

    Each panel shows the diagonal calibration reference (green dashed), the
    1-sigma (68.27%) Jeffreys band (gray fill, also reexpressed in `z_p`,
    see `compute_coverage`), and the empirical-coverage curve (black solid).
    Red dotted "staircase" guides at
    nominal `z_p = (1, 2, 3)` -- vertical to the curve, then horizontal to the
    y-axis -- are annotated with the actual nominal/empirical percentages,
    mirroring that appendix's Fig. 7. `N` calibration trials bound how close
    to `1` a measurable coverage probability can get (need `k = N` of `N`
    trials covered to even report `1`); values are clipped to
    `[0.5/N, 1 - 0.5/N]` before the `z_p` transform so a perfectly-covered
    high credible level reads as a large finite `z_p` (matching this
    plot's natural saturation near `z_max`) rather than diverging.

    Panels sit in one row for up to `max_panels_per_row` parameters and wrap
    onto two rows beyond that (e.g. 9 parameters -> 5 + 4), so many-parameter
    models (signal + foregrounds + noise) stay readable.
    """
    z_grid = np.linspace(1e-6, z_max, n_levels)
    nominal_p = 2 * stats.norm.cdf(z_grid) - 1
    empirical_p, lower_p, upper_p = compute_coverage(ranks, num_posterior_samples, nominal_p)

    n_trials = ranks.shape[0]
    eps = 0.5 / n_trials
    clip = lambda p: np.clip(p, eps, 1 - eps)
    empirical_z, lower_z, upper_z = _prob_to_z(clip(empirical_p)), _prob_to_z(clip(lower_p)), _prob_to_z(clip(upper_p))

    sigma_ticks = np.array([1, 2, 3])
    sigma_probs = 2 * stats.norm.cdf(sigma_ticks) - 1  # (0.6827, 0.9545, 0.9973)

    n_params = ranks.shape[1]
    label_fontsize = plt.rcParams["axes.labelsize"]
    annotation_fontsize = 0.72 * label_fontsize
    y_max = 4.0
    fig, axes, n_rows, n_cols = _panel_grid(n_params, max_panels_per_row)
    for j, ax in enumerate(axes):
        ax.fill_between(z_grid, lower_z[:, j], upper_z[:, j], color="gray", alpha=0.3)
        ax.plot([0, z_max], [0, z_max], color="green", ls="--", lw=1.5)
        ax.plot(z_grid, empirical_z[:, j], color="black", lw=1.5)

        for sigma, nominal_prob in zip(sigma_ticks, sigma_probs):
            idx = np.searchsorted(z_grid, sigma)
            ec_z = empirical_z[idx, j]
            empirical_prob = 2 * stats.norm.cdf(ec_z) - 1
            ax.plot([sigma, sigma, 0], [0, ec_z, ec_z], color="red", ls=":", lw=1.5)
            # Vertical (rotated) text follows the vertical guide line (nominal, fixed
            # per sigma level); horizontal text follows the horizontal one (empirical,
            # data-dependent) -- mirroring arXiv:2111.08030 Fig. 6's "vertical
            # numbers"/"horizontal numbers" convention.
            ax.annotate(
                f"{100 * nominal_prob:.2f}", xy=(sigma, 0), xytext=(1, 12), textcoords="offset points",
                rotation=-90, ha="left", va="bottom", fontsize=annotation_fontsize, color="black",
            )
            ax.annotate(
                f"{100 * empirical_prob:.2f}", xy=(0, ec_z), xytext=(8, 1), textcoords="offset points",
                ha="left", va="bottom", fontsize=annotation_fontsize, color="black",
            )
        ax.set_xlim(0, z_max)
        ax.set_ylim(0, y_max)
        # x label only where no panel sits below; y label on each row's first panel.
        if j + n_cols >= n_params:
            ax.set_xlabel(r"nominal credibility ($z_p$)")
        ax.set_title(f"${labels[j]}$")
        if j % n_cols == 0:
            ax.set_ylabel(r"empirical coverage ($z_p$)")
        else:
            ax.tick_params(labelleft=False)
    _finish_panel_grid(fig, n_rows)
    if out_path is not None:
        fig.savefig(out_path)
    return fig


def _panel_grid(n_params: int, max_panels_per_row: int):
    """`(fig, axes, n_rows, n_cols)`: one shared-y panel per parameter, wrapped onto two rows beyond `max_panels_per_row`."""
    n_rows = 1 if n_params <= max_panels_per_row else 2
    n_cols = -(-n_params // n_rows)
    fig, axes_grid = plt.subplots(n_rows, n_cols, figsize=(3.2 * n_cols, 4.6 * n_rows), sharey=True, squeeze=False)
    for ax in axes_grid.ravel()[n_params:]:
        ax.set_visible(False)
    return fig, axes_grid.ravel()[:n_params], n_rows, n_cols


def _finish_panel_grid(fig, n_rows: int) -> None:
    fig.subplots_adjust(
        left=0.07, right=0.99, bottom=0.13 / n_rows, top=1 - 0.14 / n_rows, wspace=0.05, hspace=0.35,
    )


def plot_sbc_histograms(
    ranks: np.ndarray,
    num_posterior_samples: int,
    *,
    names: Sequence[str],
    labels: Sequence[str],
    n_bins: int = 20,
    band_level: float = 0.99,
    max_panels_per_row: int = 5,
    out_path: Optional[Path] = None,
):
    """One simulation-based-calibration rank histogram per parameter (Talts et al. 2018).

    `ranks`: `(N, n_params)`, see `compute_coverage` -- for each of `N`
    calibration trials, the number of the `num_posterior_samples` posterior
    samples lying *below* the true parameter value. For a calibrated posterior
    the ranks are uniform: every one of the `n_bins` bins expects `N / n_bins`
    counts, with Binomial(N, 1/n_bins) scatter -- drawn as the gray
    `band_level` band around the dashed expectation. Unlike the coverage
    (z-z) plot, which only tests interval widths, the shape here also shows
    bias:

    - excess at high ranks (truth above most posterior samples): posterior
      biased *low*; excess at low ranks: biased *high*;
    - U shape (too many extreme ranks): overconfident (too narrow);
    - inverted-U shape: underconfident (too wide).
    """
    n_trials, n_params = ranks.shape
    edges = np.linspace(0, num_posterior_samples, n_bins + 1)
    expected = n_trials / n_bins
    low, high = stats.binom.interval(band_level, n_trials, 1.0 / n_bins)

    fig, axes, n_rows, n_cols = _panel_grid(n_params, max_panels_per_row)
    for j, ax in enumerate(axes):
        counts, _ = np.histogram(ranks[:, j], bins=edges)
        ax.axhspan(low, high, color="gray", alpha=0.3)
        ax.axhline(expected, color="green", ls="--", lw=1.5)
        # Translucent fill so the gray band stays visible underneath; solid outline on top.
        ax.stairs(counts, edges, fill=True, color="red", alpha=0.35, lw=0)
        ax.stairs(counts, edges, color="darkred", lw=1.2)
        ax.set_xlim(0, num_posterior_samples)
        ax.set_ylim(0, 2.2 * expected)
        if j + n_cols >= n_params:
            ax.set_xlabel("rank")
        ax.set_title(f"${labels[j]}$")
        if j % n_cols == 0:
            ax.set_ylabel("count")
        else:
            ax.tick_params(labelleft=False)
    _finish_panel_grid(fig, n_rows)
    if out_path is not None:
        fig.savefig(out_path)
    return fig
