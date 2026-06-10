"""Signal-template registry: the drop-in extension mechanism (req #7).

A "template" is a parametrized 1stOPhT GW energy-density spectrum
Omega_GW(f; theta_signal). Adding a new one (sound waves, turbulence, ...)
means writing a module under `templates/` that defines its physics function
and a `SignalTemplate` subclass decorated with `@register_template`, then
importing that module from `templates/__init__.py` -- nothing else in the
package changes: `prior.py`, `simulator.py`, `run_sequential_sbi.py`, and
`plot_results.py` are all written generically against
`get_template(config.template.name)` and
`template.param_names` / `.param_labels` / `.default_prior_spec()`.
"""
from __future__ import annotations

from abc import ABC, abstractmethod

import torch

TEMPLATE_REGISTRY: dict[str, type["SignalTemplate"]] = {}


class SignalTemplate(ABC):
    """Base class for a parametrized 1stOPhT GW energy-density spectrum."""

    name: str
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
    """Class decorator that adds `cls` to `TEMPLATE_REGISTRY` under `cls.name`."""
    if cls.name in TEMPLATE_REGISTRY:
        raise ValueError(f"Template name {cls.name!r} is already registered to {TEMPLATE_REGISTRY[cls.name]!r}")
    TEMPLATE_REGISTRY[cls.name] = cls
    return cls


def get_template(name: str) -> SignalTemplate:
    """Instantiate the registered template named `name`.

    Raises `KeyError` listing the available names if `name` is unknown --
    typically because the module that registers it was never imported (see
    `templates/__init__.py`).
    """
    try:
        return TEMPLATE_REGISTRY[name]()
    except KeyError:
        available = ", ".join(sorted(TEMPLATE_REGISTRY)) or "(none registered -- is `sbi1opht.templates` imported?)"
        raise KeyError(f"Unknown template {name!r}. Available: {available}") from None
