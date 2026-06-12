"""Broken power-law (envelope-approximation) 1stOPhT template."""
from __future__ import annotations

import torch

from .. import constants
from .base import SignalTemplate, register_template

@register_template
class BrokenPowerLaw(SignalTemplate):
    """Broken power-law template with fixed spectral indices.

    Signal parameters (in `param_names` order), all in log10:
      `log10_fp`              -- peak frequency f_p / Hz
      `log10_amp`             -- amplitude h^2 Omega_GW(f_p)
    """

    name = "broken_power_law"
    param_names = ["log10_fp", "log10_amp"]
    param_labels = [
        r"\log_{10}(f_p/\mathrm{Hz})",
        r"\log_{10}(h^2\Omega_\mathrm{GW}(f_p))",
    ]

    def omega_gw(self, f: torch.Tensor, theta: torch.Tensor) -> torch.Tensor:
        log10_fp = theta[..., 0].unsqueeze(-1)
        log10_amp = theta[..., 1].unsqueeze(-1)
        f_p = 10.0**log10_fp
        amp = 10.0**log10_amp
        n1 = constants.BUBBLE_ENVELOPE_N1
        n2 = constants.BUBBLE_ENVELOPE_N2
        a1 = constants.BUBBLE_ENVELOPE_A1
        x = f / f_p
        return amp * x**n1 * (0.5 + 0.5 * x**a1) ** ((n2 - n1) / a1)
    
    def default_prior_spec(self) -> dict:
        return {
            "log10_fp": {"dist": "uniform", "low": -5.0, "high": 0.0},
            "log10_amp": {"dist": "uniform", "low": -15.0, "high": -6.0},
        }