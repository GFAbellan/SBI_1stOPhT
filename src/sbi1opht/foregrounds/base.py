"""Foreground-template registry (req #7): mirrors `templates/base.py`.

Empty today -- no astrophysical foreground is implemented yet -- but the
extension point is real: a foreground contributes an *additive* term to the
total signal energy density, `Omega_total = Omega_signal + sum(Omega_fg)`,
evaluated on the same frequency grid. Wiring one in later means: (1) write
`foregrounds/<name>.py` with an `omega_foreground(f, theta_fg)` function and
a `@register_foreground class <Name>Foreground(ForegroundTemplate)`, (2)
import it from `foregrounds/__init__.py`, (3) list it under the `foregrounds:`
key in the YAML config, and (4) extend `simulator.Simulator` to sum its
contribution into `Omega_signal` before the chi-square-like combination --
no other module changes.
"""
from __future__ import annotations

from abc import ABC, abstractmethod

import torch

FOREGROUND_REGISTRY: dict[str, type["ForegroundTemplate"]] = {}


class ForegroundTemplate(ABC):
    """Base class for an additive astrophysical-foreground spectrum."""

    name: str
    param_names: list[str]
    param_labels: list[str]

    @abstractmethod
    def omega_gw(self, f: torch.Tensor, theta: torch.Tensor) -> torch.Tensor:
        """Evaluate this foreground's additive h^2 Omega_GW(f) contribution.

        Same calling convention as `SignalTemplate.omega_gw`: `theta` has
        shape `(..., n_params)` (columns ordered as `param_names`), `f` has
        shape `(n_freq,)`, and the result broadcasts to `(..., n_freq)`.
        """

    @abstractmethod
    def default_prior_spec(self) -> dict:
        """This foreground's default priors over its own `param_names`."""


def register_foreground(cls):
    """Class decorator that adds `cls` to `FOREGROUND_REGISTRY` under `cls.name`."""
    if cls.name in FOREGROUND_REGISTRY:
        raise ValueError(f"Foreground name {cls.name!r} is already registered to {FOREGROUND_REGISTRY[cls.name]!r}")
    FOREGROUND_REGISTRY[cls.name] = cls
    return cls


def get_foreground(name: str) -> ForegroundTemplate:
    """Instantiate the registered foreground named `name` (see `get_template`)."""
    try:
        return FOREGROUND_REGISTRY[name]()
    except KeyError:
        available = ", ".join(sorted(FOREGROUND_REGISTRY)) or "(none registered yet)"
        raise KeyError(f"Unknown foreground {name!r}. Available: {available}") from None
