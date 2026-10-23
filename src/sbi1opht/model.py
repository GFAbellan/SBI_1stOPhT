"""The full spectral model: signal template + foregrounds + LISA noise.

`SpectralModel` is the one place that knows how `theta`'s columns map onto
the model's components, in this authoritative order (used package-wide --
`Simulator`, the joint prior, the mock-observation fiducials, the stored
simulation manifests, `run_mcmc.py`'s likelihood, every plot):

    [*template.param_names, *foreground_1.param_names, ..., "P", "A"]

i.e. the 1stOPhT signal parameters, then each active foreground's
parameters (in `config.foregrounds` order; a fixed foreground such as
"MBHB" contributes none), then the two LISA noise amplitudes. Everything
that evaluates spectra from `theta` goes through `omega_signal`/
`omega_foregrounds`/`omega_sky`/`omega_noise` here, so the simulator, the
likelihood, and the plots cannot disagree about which column is which.
"""
from __future__ import annotations

import torch

from . import constants, noise
from .foregrounds import get_foregrounds
from .templates import get_template

NOISE_PARAM_NAMES = ["P", "A"]
NOISE_PARAM_LABELS = [r"A_p", r"A_{\rm acc}"]

_NOISE_FUNCTIONS = {"AA": noise.Omega_noiseh2_AA, "TT": noise.Omega_noiseh2_TT}


class SpectralModel:
    """A signal template plus zero or more additive foregrounds, over LISA noise."""

    def __init__(self, template, foregrounds=()):
        self.template = template
        self.foregrounds = list(foregrounds)

        n = len(template.param_names)
        self._signal_slice = slice(0, n)
        self._foreground_slices = []
        for fg in self.foregrounds:
            self._foreground_slices.append(slice(n, n + len(fg.param_names)))
            n += len(fg.param_names)
        self._noise_index = n

        names = self.param_names
        duplicates = sorted({name for name in names if names.count(name) > 1})
        if duplicates:
            raise ValueError(f"Parameter name(s) {duplicates} appear more than once across the template/foregrounds/noise")

    @classmethod
    def from_config(cls, config) -> "SpectralModel":
        """The model a config describes: `config.template` (name + parametrization) plus every foreground in `config.foregrounds`."""
        return cls(
            get_template(config.template.name, config.template.parametrization),
            get_foregrounds(config.foregrounds),
        )

    @property
    def param_names(self) -> list[str]:
        return [
            *self.template.param_names,
            *(name for fg in self.foregrounds for name in fg.param_names),
            *NOISE_PARAM_NAMES,
        ]

    @property
    def param_labels(self) -> list[str]:
        """Corner-plot labels, in `param_names` order."""
        return [
            *self.template.param_labels,
            *(label for fg in self.foregrounds for label in fg.param_labels),
            *NOISE_PARAM_LABELS,
        ]

    def omega_signal(self, f: torch.Tensor, theta: torch.Tensor) -> torch.Tensor:
        """The 1stOPhT signal's h^2 Omega_GW: `theta (..., n_params)` -> `(..., n_freq)`."""
        return self.template.omega_gw(f, theta[..., self._signal_slice])

    def omega_foregrounds(self, f: torch.Tensor, theta: torch.Tensor) -> dict[str, torch.Tensor]:
        """Each active foreground's h^2 Omega_GW, keyed by its registry name, in config order."""
        return {
            fg.name: fg.omega_gw(f, theta[..., sl])
            for fg, sl in zip(self.foregrounds, self._foreground_slices)
        }

    def omega_sky(self, f: torch.Tensor, theta: torch.Tensor) -> torch.Tensor:
        """Total stochastic sky signal: the 1stOPhT signal plus every foreground."""
        total = self.omega_signal(f, theta)
        for omega_fg in self.omega_foregrounds(f, theta).values():
            total = total + omega_fg
        return total

    def noise_params(self, theta: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """`(P, A)`, each `(..., 1)` -- the trailing singleton broadcasts against the frequency axis."""
        i = self._noise_index
        return theta[..., i : i + 1], theta[..., i + 1 : i + 2]

    def omega_noise(self, f: torch.Tensor, theta: torch.Tensor, channel: str) -> torch.Tensor:
        """LISA noise h^2 Omega in `channel` ("AA" or "TT"): `theta (..., n_params)` -> `(..., n_freq)`."""
        P, A = self.noise_params(theta)
        return _NOISE_FUNCTIONS[channel](f, constants.LISA_ARM_LENGTH, constants.SPEED_OF_LIGHT, P, A)
