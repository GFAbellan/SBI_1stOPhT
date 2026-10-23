"""Derived-parameter constraints: re-express samples in another parametrization of the signal.

A signal template can be registered in several parametrizations of the same
spectrum (see `templates.base`). SBI and Nautilus sample in the one the
config selects (`template.parametrization`); `to_param_space` converts their
samples to another one -- for corner plots of derived parameters, and to
compare runs made in different parametrizations on the same axes.
Non-signal columns (foregrounds, noise) pass through unchanged.

Bubble envelope, `"cosmo"` <-> `"peak"` (relations in `templates.bubbles`):

- cosmo -> peak is a deterministic function of each sample.
- peak -> cosmo is one-to-many: every `log10_T` along the degeneracy line
  gives the same spectrum. The map `(log10_T, log10_betaH, log10_kappaAlphaBlob)
  -> (log10_T, log10_f_peak, log10_A_peak)` is triangular with a constant
  Jacobian (determinant 2), so a uniform box prior on the cosmo parameters
  is a uniform density in `(log10_T, peak)` over a sheared box. Drawing
  `log10_T` uniformly over its box range, solving for `log10_betaH` and
  `log10_kappaAlphaBlob`, and keeping only draws inside their boxes thus
  turns peak-space posterior samples into exact samples of the posterior
  under the cosmo uniform box prior (taken from `config.priors`) -- provided
  the peak prior covers everywhere the likelihood is non-negligible, which
  any peak box comfortably containing the posterior does.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
import torch

from .prior import spec_bounds
from .templates import get_template
from .templates import bubbles

_BUBBLE_COSMO = ("log10_T", "log10_betaH", "log10_kappaAlphaBlob")


def _bubble_cosmo_to_peak(signal, priors, rng, n_draws):
    theta = torch.as_tensor(signal, dtype=torch.float64)
    log10_f_peak, log10_A_peak = bubbles.peak_from_cosmo(theta[:, 0], theta[:, 1], theta[:, 2])
    return torch.stack([log10_f_peak, log10_A_peak], dim=-1).numpy(), np.arange(len(signal))


def _bubble_peak_to_cosmo(signal, priors, rng, n_draws):
    box = [_uniform_bounds(priors, name) for name in _BUBBLE_COSMO]
    rows = np.repeat(np.arange(len(signal)), n_draws)
    peak = torch.as_tensor(signal[rows], dtype=torch.float64)
    log10_T = torch.as_tensor(rng.uniform(*box[0], size=len(rows)), dtype=torch.float64)
    log10_betaH, log10_kappaAlphaBlob = bubbles.cosmo_from_peak(peak[:, 0], peak[:, 1], log10_T)
    cosmo = torch.stack([log10_T, log10_betaH, log10_kappaAlphaBlob], dim=-1).numpy()
    inside = np.all([(cosmo[:, i] >= low) & (cosmo[:, i] <= high) for i, (low, high) in enumerate(box)], axis=0)
    return cosmo[inside], rows[inside]


# (template name, from, to) -> (converter, deterministic). A converter maps
# `(signal (N, n_from), config.priors, rng, n_draws)` to `(converted (M, n_to),
# rows (M,))`, `rows` being the input row each output row came from.
_CONVERTERS = {
    ("bubble_envelope", "cosmo", "peak"): (_bubble_cosmo_to_peak, True),
    ("bubble_envelope", "peak", "cosmo"): (_bubble_peak_to_cosmo, False),
}


def _uniform_bounds(priors: dict, name: str) -> tuple[float, float]:
    spec = priors.get(name)
    if spec is None or spec.get("dist") != "uniform":
        raise ValueError(
            f"Converting to {name!r} needs a uniform prior box for it in config.priors "
            f"(the target prior of the derived constraints); got {spec!r}"
        )
    return float(spec["low"]), float(spec["high"])


def derived_fiducials(template_name: str, fiducials: dict) -> dict:
    """Fiducials of `template_name`'s other parametrizations that follow deterministically from `fiducials`."""
    derived = {}
    for (name, source, target), (convert, deterministic) in _CONVERTERS.items():
        source_names = get_template(name, source).param_names
        if name != template_name or not deterministic or not all(n in fiducials for n in source_names):
            continue
        values, _ = convert(np.array([[float(fiducials[n]) for n in source_names]]), None, None, 1)
        derived.update(zip(get_template(name, target).param_names, values[0].tolist()))
    return derived


@dataclass
class SamplesInSpace:
    """Samples (and everything a corner plot needs about them) in one parameter space."""

    samples: np.ndarray
    weights: Optional[np.ndarray]
    names: list[str]
    labels: list[str]
    ranges: list[tuple[Optional[float], Optional[float]]]
    fiducials: list[Optional[float]]


def to_param_space(
    samples, config, model, space: str = "sampled", *,
    weights=None, rng: Optional[np.random.Generator] = None, n_draws: int = 1,
) -> SamplesInSpace:
    """Re-express `samples` `(N, len(model.param_names))` in parametrization `space` of the signal.

    `space`: `"sampled"` (no conversion) or a parametrization name of
    `model.template` (e.g. `"cosmo"`, `"peak"`). A one-to-many conversion
    draws `n_draws` candidates per input sample and keeps those inside the
    target prior box, so the output can have fewer (or more) rows than the
    input; `weights` follow their rows. `ranges`/`fiducials` come from
    `config.priors`/`config.fiducials` (`None` where a parameter has none).
    """
    template = model.template
    source = template.parametrization
    target = source if space == "sampled" else space
    samples = np.asarray(samples)
    n_signal = len(template.param_names)

    if target == source:
        signal, rows = samples[:, :n_signal], np.arange(len(samples))
        target_template = template
    else:
        try:
            convert, _ = _CONVERTERS[(template.name, source, target)]
        except KeyError:
            available = sorted(f"{s} -> {t}" for n, s, t in _CONVERTERS if n == template.name)
            raise ValueError(
                f"No conversion of template {template.name!r} from {source!r} to {target!r}; available: {available}"
            ) from None
        rng = rng if rng is not None else np.random.default_rng(0)
        signal, rows = convert(samples[:, :n_signal], config.priors, rng, n_draws)
        target_template = get_template(template.name, target)

    names = [*target_template.param_names, *model.param_names[n_signal:]]
    return SamplesInSpace(
        samples=np.hstack([signal, samples[rows, n_signal:]]),
        weights=None if weights is None else np.asarray(weights)[rows],
        names=names,
        labels=[*target_template.param_labels, *model.param_labels[n_signal:]],
        ranges=[spec_bounds(config.priors.get(name)) for name in names],
        fiducials=[config.fiducials.get(name) for name in names],
    )
