"""Joint prior over signal + noise parameters.

Builds a `sbi.utils.MultipleIndependent` joint distribution over
`model.SpectralModel.param_names` (signal, then foreground, then the LISA
noise parameters `P`, `A`), with each marginal's family and parameters read
from `config.priors`. This deliberately replaces the
original pipeline's hand-rolled `CustomPrior` / `process_prior` / `bounds()`
machinery (~70 lines spread across the training notebook): `MultipleIndependent`
*is* a fully-functional `torch.distributions.Distribution` -- `.sample()` and
`.log_prob()` work out of the box and it plugs directly into `SNPE(prior=...)`
-- so no wrapper class is needed. This simplifies the *implementation* only;
the prior *distributions* are read from the config and default to the values
the original "narrow priors" configuration used (see `default_config.yaml`
and `templates.bubbles.BubbleEnvelopeTemplate.default_prior_spec`).
"""
from __future__ import annotations

from typing import Optional

import torch
from sbi.utils import MultipleIndependent
from torch.distributions import Distribution, Normal, Uniform

_DIST_BUILDERS = {
    "uniform": lambda spec, device: Uniform(
        torch.tensor([float(spec["low"])], device=device), torch.tensor([float(spec["high"])], device=device)
    ),
    "normal": lambda spec, device: Normal(
        torch.tensor([float(spec["loc"])], device=device), torch.tensor([float(spec["scale"])], device=device)
    ),
}


def _build_marginal(name: str, spec: dict, device) -> Distribution:
    try:
        builder = _DIST_BUILDERS[spec["dist"]]
    except KeyError:
        raise ValueError(
            f"Prior for {name!r} has unknown dist family {spec.get('dist')!r}; expected one of {sorted(_DIST_BUILDERS)}"
        ) from None
    return builder(spec, device)


def prior_ranges(config, model) -> list[tuple[Optional[float], Optional[float]]]:
    """Per-parameter hard bounds straight from `config.priors`, in `model.param_names` order.

    For `getdist.MCSamples(ranges=...)` (corner-plot bounds should reflect
    the prior's actual support, not be guessed from the posterior samples'
    spread): a `uniform` spec's `low`/`high` become the bound directly; a
    `normal` spec has no `low`/`high` keys and infinite support, so it maps
    to `(None, None)` -- which `MCSamples.setRanges` documents as "assumed
    to be unbounded".
    """
    return [spec_bounds(config.priors[name]) for name in model.param_names]


def spec_bounds(spec: Optional[dict]) -> tuple[Optional[float], Optional[float]]:
    """`(low, high)` of one `config.priors` entry; `(None, None)` for unbounded (`normal`) or absent (`None`) specs."""
    spec = spec or {}
    low, high = spec.get("low"), spec.get("high")
    return float(low) if low is not None else None, float(high) if high is not None else None


def spec_plot_limits(spec: Optional[dict], n_sigma: float = 5.0) -> Optional[tuple[float, float]]:
    """Axis limits spanning one `config.priors` entry: a `uniform`'s bounds, a `normal`'s `loc +- n_sigma * scale`.

    `None` for an absent spec (e.g. a derived parameter with no prior in the config).
    """
    if spec is None:
        return None
    if spec["dist"] == "uniform":
        return float(spec["low"]), float(spec["high"])
    loc, scale = float(spec["loc"]), float(spec["scale"])
    return loc - n_sigma * scale, loc + n_sigma * scale


def build_prior(config, model, *, device=None) -> MultipleIndependent:
    """Build the joint prior over `model.param_names` (a `model.SpectralModel`), on `device`.

    `config.priors` must contain each of these names, mapping to a
    `{dist: "uniform"|"normal", ...family kwargs...}` spec -- validated by
    `config.load_config` before this is called.

    `device` must match wherever `SNPE` will train (`str(simulator.device)`,
    e.g. `"cuda:0"`): `sbi.inference.SNPE.__init__` asserts the prior and the
    training device agree (`check_if_prior_on_device`), since `theta` drawn
    from `proposal.sample(...)` -- the prior in round 0, `posterior` in later
    rounds -- must live alongside the density estimator it is trained
    against. Defaults to CPU (`device=None` -> every marginal's parameter
    tensors are constructed with no `device=`, i.e. on CPU) for callers that
    only need `.sample()`/`.log_prob()` standalone (no `SNPE` involved).
    """
    names = model.param_names
    marginals = [_build_marginal(name, config.priors[name], device) for name in names]
    return MultipleIndependent(marginals, validate_args=False)
