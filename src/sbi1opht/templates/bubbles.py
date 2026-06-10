"""Bubble-collision (envelope-approximation) 1stOPhT template.

1:1 port of the `fb`/`Nbpl`/`Sbpl`/`omegaGWhsqr`/`Omega_bubble_coll_envelope`
chain (different_signals.jl:34-82; envelope model of Lewicki & Vaskonen,
arXiv:2208.11697 -- see also `constants.BUBBLE_ENVELOPE_*` for the fixed
shape parameters and the carried-over `fb_over_beta` ambiguity note).
"""
from __future__ import annotations

import torch

from .. import constants, cosmo
from .base import SignalTemplate, register_template


def _fb(T, betaH, fb_over_beta):
    """Spectral break frequency (different_signals.jl:34-36)."""
    return cosmo.aHovera(T) * fb_over_beta * betaH


def _n_bpl(n1, n2, a1):
    """Broken-power-law continuity normalization (different_signals.jl:38-40)."""
    return 2.0 ** ((n1 - n2) / a1)


def _s_bpl(f, n1, n2, a1, T, betaH, fb_over_beta):
    """Broken-power-law shape factor (different_signals.jl:42-47)."""
    fb_val = _fb(T, betaH, fb_over_beta)
    x = f / fb_val
    return _n_bpl(n1, n2, a1) * x**n1 * (1 + x**a1) ** ((n2 - n1) / a1)


def _omega_gw_hsqr(f, T, betaH, kappa_alpha_blob, delta, n1, n2, a1, fb_over_beta):
    """Generic broken-power-law GW energy-density spectrum (different_signals.jl:49-55)."""
    p = q = 2
    return (
        cosmo.Fhsqr(T) * delta * kappa_alpha_blob**p * betaH ** (-q)
        * _s_bpl(f, n1, n2, a1, T, betaH, fb_over_beta)
    )


def omega_bubble_coll_envelope(f, log10_T, log10_betaH, log10_kappaAlphaBlob):
    """Bubble-collision envelope spectrum h^2 Omega_GW(f) (different_signals.jl:58-82).

    `f`: (n_freq,) frequency grid [Hz]. The three `log10_*` arguments
    broadcast against `f` (pass them with a trailing singleton axis, e.g.
    shape `(batch, 1)`, to evaluate a batch of parameters on a shared grid).
    """
    T = 10.0**log10_T
    betaH = 10.0**log10_betaH
    kappaAlphaBlob = 10.0**log10_kappaAlphaBlob
    return _omega_gw_hsqr(
        f,
        T,
        betaH,
        kappaAlphaBlob,
        constants.BUBBLE_ENVELOPE_DELTA,
        constants.BUBBLE_ENVELOPE_N1,
        constants.BUBBLE_ENVELOPE_N2,
        constants.BUBBLE_ENVELOPE_A1,
        constants.BUBBLE_ENVELOPE_FB_OVER_BETA,
    )


@register_template
class BubbleEnvelopeTemplate(SignalTemplate):
    """Envelope-approximation bubble-collision GW spectrum.

    Signal parameters (in `param_names` order), all in log10:
      `log10_T`               -- reheating temperature T_* / GeV
      `log10_betaH`           -- inverse PT duration beta_*/H_*
      `log10_kappaAlphaBlob`  -- efficiency factor kappa * alpha / (1 + alpha)
    """

    name = "bubble_envelope"
    param_names = ["log10_T", "log10_betaH", "log10_kappaAlphaBlob"]
    param_labels = [
        r"\log_{10}(T_*/\mathrm{GeV})",
        r"\log_{10}(\beta_*/H_*)",
        r"\log_{10}(\kappa\alpha/(1+\alpha))",
    ]

    def omega_gw(self, f: torch.Tensor, theta: torch.Tensor) -> torch.Tensor:
        log10_T = theta[..., 0].unsqueeze(-1)
        log10_betaH = theta[..., 1].unsqueeze(-1)
        log10_kappaAlphaBlob = theta[..., 2].unsqueeze(-1)
        return omega_bubble_coll_envelope(f, log10_T, log10_betaH, log10_kappaAlphaBlob)

    def default_prior_spec(self) -> dict:
        """The pipeline's "narrow" priors (`use_narrow_priors = True` in the original notebook).

        A "wide" alternative also exists in the original
        (`log10_T: [-1, 5]`, `log10_betaH: [1, 4]`, `log10_kappaAlphaBlob: [-3, 0]`)
        and is documented as a commented-out option in `default_config.yaml`.
        """
        return {
            "log10_T": {"dist": "uniform", "low": 1.0, "high": 3.0},
            "log10_betaH": {"dist": "uniform", "low": 1.0, "high": 3.0},
            "log10_kappaAlphaBlob": {"dist": "uniform", "low": -2.0, "high": 0.0},
        }
