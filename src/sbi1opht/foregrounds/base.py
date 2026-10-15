"""Foreground-template registry: mirrors `templates/base.py`.

A foreground contributes an *additive* term to the stochastic sky signal,
`Omega_sky = Omega_signal + sum(Omega_fg)`, evaluated on the same frequency
grid. `model.SpectralModel` does the summing (and lays out each active
foreground's parameters in `theta`), so `Simulator`, `run_mcmc.py`'s
likelihood, and the plotting all pick a new foreground up for free. Adding
one means: (1) write its `omega_*(f, ...)` physics function and a
`@register_foreground class <Name>Foreground(ForegroundTemplate)` in a module
under `foregrounds/`, (2) import that module from `foregrounds/__init__.py`,
and (3) list its `name` under `foregrounds:` in the YAML config, with a
fiducial and a prior for each of its `param_names`.

A foreground may have *no* free parameters (`param_names = []`, e.g. the
fixed MBHB background): it then still adds its spectrum to every
simulation, but contributes no `theta` columns, fiducials, or priors.
"""
from __future__ import annotations

from abc import ABC, abstractmethod

import torch

FOREGROUND_REGISTRY: dict[str, type["ForegroundTemplate"]] = {}


class ForegroundTemplate(ABC):
    """Base class for an additive astrophysical-foreground spectrum."""

    name: str  # registry key, as listed under `foregrounds:` in the config
    display_name: str  # legend label in plots
    param_names: list[str]
    param_labels: list[str]

    @abstractmethod
    def omega_gw(self, f: torch.Tensor, theta: torch.Tensor) -> torch.Tensor:
        """Evaluate this foreground's additive h^2 Omega_GW(f) contribution.

        Same calling convention as `SignalTemplate.omega_gw`: `theta` has
        shape `(..., n_params)` (columns ordered as `param_names`; a trailing
        axis of size 0 for a parameter-free foreground), `f` has shape
        `(n_freq,)`, and the result broadcasts to `(..., n_freq)`.
        """

    @abstractmethod
    def default_prior_spec(self) -> dict:
        """This foreground's default priors over its own `param_names` (`{}` if it has none)."""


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
        available = ", ".join(sorted(FOREGROUND_REGISTRY)) or "(none registered -- is `sbi1opht.foregrounds` imported?)"
        raise KeyError(f"Unknown foreground {name!r}. Available: {available}") from None


def get_foregrounds(names) -> list[ForegroundTemplate]:
    """`[get_foreground(name) for name in names]`, preserving order (which sets their `theta` column order)."""
    return [get_foreground(name) for name in names]
