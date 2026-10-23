"""Signal-template registry: the drop-in extension mechanism.

A "template" is a parametrized 1stOPhT GW energy-density spectrum
Omega_GW(f; theta_signal). Adding a new one (sound waves, turbulence, ...)
means writing a module under `templates/` that defines its physics function
and a `SignalTemplate` subclass decorated with `@register_template`, then
importing that module from `templates/__init__.py` -- nothing else in the
package changes: `prior.py`, `simulator.py`, `run_sequential_sbi.py`, and
`plot_results.py` are all written generically against
`get_template(config.template.name, config.template.parametrization)` and
`template.param_names` / `.param_labels` / `.default_prior_spec()`.

One spectrum family can be registered under several *parametrizations*
(e.g. the bubble template's cosmological parameters vs. its peak frequency
and amplitude): the classes share `name`, differ in `parametrization`, and
`sbi1opht.derived` converts posterior samples between them.
"""
from __future__ import annotations

from abc import ABC, abstractmethod

import torch

TEMPLATE_REGISTRY: dict[tuple[str, str], type["SignalTemplate"]] = {}

DEFAULT_PARAMETRIZATION = "cosmo"


class SignalTemplate(ABC):
    """Base class for a parametrized 1stOPhT GW energy-density spectrum."""

    name: str
    parametrization: str = DEFAULT_PARAMETRIZATION
    param_names: list[str]
    param_labels: list[str]

    @abstractmethod
    def omega_gw(self, f: torch.Tensor, theta: torch.Tensor) -> torch.Tensor:
        """Evaluate h^2 Omega_GW(f) for a batch of signal parameters.

        Parameters
        ----------
        f : (n_freq,)
            Frequency grid [Hz].
        theta : (..., n_params)
            Signal-parameter batch; the last axis is ordered as `param_names`.

        Returns
        -------
        (..., n_freq) tensor, broadcasting `theta`'s leading (batch) shape against `f`.
        """

    @abstractmethod
    def default_prior_spec(self) -> dict:
        """This template's default priors over its own `param_names`.

        Returned as `{param_name: {dist: ..., <dist kwargs>}}`, the same
        per-parameter schema as `config.priors` -- used to populate
        `default_config.yaml` and to validate user-supplied configs.
        """


def register_template(cls):
    """Class decorator that adds `cls` to `TEMPLATE_REGISTRY` under `(cls.name, cls.parametrization)`."""
    key = (cls.name, cls.parametrization)
    if key in TEMPLATE_REGISTRY:
        raise ValueError(f"Template {key!r} is already registered to {TEMPLATE_REGISTRY[key]!r}")
    TEMPLATE_REGISTRY[key] = cls
    return cls


def get_template(name: str, parametrization: str = DEFAULT_PARAMETRIZATION) -> SignalTemplate:
    """Instantiate the registered template `name` in the given `parametrization`.

    Raises `KeyError` listing the available `(name, parametrization)` pairs
    if the pair is unknown -- typically because the module that registers it
    was never imported (see `templates/__init__.py`).
    """
    try:
        return TEMPLATE_REGISTRY[(name, parametrization)]()
    except KeyError:
        available = (
            ", ".join(f"{n} ({p})" for n, p in sorted(TEMPLATE_REGISTRY))
            or "(none registered -- is `sbi1opht.templates` imported?)"
        )
        raise KeyError(f"Unknown template {name!r} with parametrization {parametrization!r}. Available: {available}") from None


def alternate_param_names(name: str, parametrization: str) -> list[str]:
    """Parameter names of template `name`'s *other* registered parametrizations."""
    return [
        param
        for (other_name, other_parametrization), cls in TEMPLATE_REGISTRY.items()
        if other_name == name and other_parametrization != parametrization
        for param in cls.param_names
    ]
