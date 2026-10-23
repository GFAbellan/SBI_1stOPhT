"""Bubble-collision (envelope-approximation) 1stOPhT template.

Implements the `fb`/`Nbpl`/`Sbpl`/`omegaGWhsqr`/`Omega_bubble_coll_envelope`
chain (envelope model of Lewicki & Vaskonen, arXiv:2208.11697 -- see also
`constants.BUBBLE_ENVELOPE_*` for the fixed shape parameters and the
`fb_over_beta` ambiguity note).

Registered in two parametrizations of the same spectrum:

- `"cosmo"`: `(log10_T, log10_betaH, log10_kappaAlphaBlob)`. Only two
  combinations of these reach the spectrum, so their posterior is a thin,
  sharp-edged line (hard for NPE to resolve).
- `"peak"`: `(log10_f_peak, log10_A_peak)`, the location [Hz] and height
  (h^2 Omega_GW) of the spectrum's maximum -- exactly the two combinations
  the data constrain:

      log10 f_peak = log10[aHovera(T) * fb_over_beta * X_PEAK] + log10 betaH
      log10 A_peak = log10[Fhsqr(T) * delta * S_PEAK] + 2 log10 kappaAlphaBlob - 2 log10 betaH

  with `X_PEAK = f_peak / f_b = (-n1/n2)^(1/a1)` and `S_PEAK` the shape
  factor there. `peak_from_cosmo`/`cosmo_from_peak` convert between the two;
  going back to cosmo needs `log10_T` supplied (see `sbi1opht.derived`).
"""
from __future__ import annotations

import torch

from .. import constants, cosmo
from .base import SignalTemplate, register_template


def _fb(T, betaH, fb_over_beta):
    """Spectral break frequency."""
    return cosmo.aHovera(T) * fb_over_beta * betaH


def _n_bpl(n1, n2, a1):
    """Broken-power-law continuity normalization."""
    return 2.0 ** ((n1 - n2) / a1)


def _bpl_shape(x, n1, n2, a1):
    """Broken-power-law shape factor at `x = f / f_b` (normalized so that it equals 1 at `x = 1`)."""
    return _n_bpl(n1, n2, a1) * x**n1 * (1 + x**a1) ** ((n2 - n1) / a1)


def _s_bpl(f, n1, n2, a1, T, betaH, fb_over_beta):
    """Broken-power-law shape factor."""
    return _bpl_shape(f / _fb(T, betaH, fb_over_beta), n1, n2, a1)


# Exponents of kappa*alpha/(1+alpha) and beta/H in the amplitude.
_P = _Q = 2


def _omega_gw_hsqr(f, T, betaH, kappa_alpha_blob, delta, n1, n2, a1, fb_over_beta):
    """Generic broken-power-law GW energy-density spectrum."""
    return (
        cosmo.Fhsqr(T) * delta * kappa_alpha_blob**_P * betaH ** (-_Q)
        * _s_bpl(f, n1, n2, a1, T, betaH, fb_over_beta)
    )


_N1, _N2, _A1 = constants.BUBBLE_ENVELOPE_N1, constants.BUBBLE_ENVELOPE_N2, constants.BUBBLE_ENVELOPE_A1
# The spectrum's maximum: d(shape)/dx = 0 at x^a1 = -n1/n2. In units of the
# break frequency f_b and of Omega(f_b) (the shape is 1 at f_b).
X_PEAK = (-_N1 / _N2) ** (1.0 / _A1)
S_PEAK = _bpl_shape(X_PEAK, _N1, _N2, _A1)


def _log10_f_peak_over_betaH(T):
    """log10 of f_peak / (beta/H) [Hz], a function of T only (via g*, g*S)."""
    return torch.log10(cosmo.aHovera(T) * constants.BUBBLE_ENVELOPE_FB_OVER_BETA * X_PEAK)


def _log10_A_peak_offset(T):
    """log10 of A_peak / (kappaAlphaBlob^p * betaH^-q), a function of T only (via g*, g*S)."""
    return torch.log10(cosmo.Fhsqr(T) * constants.BUBBLE_ENVELOPE_DELTA * S_PEAK)


def peak_from_cosmo(log10_T, log10_betaH, log10_kappaAlphaBlob):
    """`(log10_f_peak, log10_A_peak)`: the envelope spectrum's peak frequency [Hz] and height h^2 Omega_GW.

    Tensors of any (shared, broadcastable) shape; evaluate in float64.
    """
    T = 10.0**log10_T
    log10_f_peak = _log10_f_peak_over_betaH(T) + log10_betaH
    log10_A_peak = _log10_A_peak_offset(T) + _P * log10_kappaAlphaBlob - _Q * log10_betaH
    return log10_f_peak, log10_A_peak


def cosmo_from_peak(log10_f_peak, log10_A_peak, log10_T):
    """`(log10_betaH, log10_kappaAlphaBlob)` reproducing a given peak at temperature `log10_T`.

    The inverse of `peak_from_cosmo` along its one-dimensional degeneracy: any
    `log10_T` reproduces the same peak (hence the same spectrum), so it must
    be supplied.
    """
    T = 10.0**log10_T
    log10_betaH = log10_f_peak - _log10_f_peak_over_betaH(T)
    log10_kappaAlphaBlob = (log10_A_peak - _log10_A_peak_offset(T) + _Q * log10_betaH) / _P
    return log10_betaH, log10_kappaAlphaBlob


def omega_bubble_coll_envelope(f, log10_T, log10_betaH, log10_kappaAlphaBlob):
    """Bubble-collision envelope spectrum h^2 Omega_GW(f).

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


def omega_bubble_peak(f, log10_f_peak, log10_A_peak):
    """Bubble-collision envelope spectrum h^2 Omega_GW(f), parametrized by its peak.

    Identical to `omega_bubble_coll_envelope` at the matching
    `peak_from_cosmo` values; broadcasting as there.
    """
    x = X_PEAK * f / 10.0**log10_f_peak
    return 10.0**log10_A_peak * _bpl_shape(x, _N1, _N2, _A1) / S_PEAK


@register_template
class BubbleEnvelopeTemplate(SignalTemplate):
    """Envelope-approximation bubble-collision GW spectrum.

    Signal parameters (in `param_names` order), all in log10:
      `log10_T`               -- reheating temperature T_* / GeV
      `log10_betaH`           -- inverse PT duration beta_*/H_*
      `log10_kappaAlphaBlob`  -- efficiency factor kappa * alpha / (1 + alpha)
    """

    name = "bubble_envelope"
    parametrization = "cosmo"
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


@register_template
class BubbleEnvelopePeakTemplate(SignalTemplate):
    """The envelope-approximation spectrum, parametrized by its peak.

    Signal parameters (in `param_names` order), both in log10:
      `log10_f_peak`  -- frequency of the spectrum's maximum [Hz]
      `log10_A_peak`  -- h^2 Omega_GW at that maximum
    See the module docstring for the map to/from the `"cosmo"` parameters.
    """

    name = "bubble_envelope"
    parametrization = "peak"
    param_names = ["log10_f_peak", "log10_A_peak"]
    param_labels = [
        r"\log_{10}(f_{\rm peak}/\mathrm{Hz})",
        r"\log_{10}(h^2\Omega_{\rm peak})",
    ]

    def omega_gw(self, f: torch.Tensor, theta: torch.Tensor) -> torch.Tensor:
        log10_f_peak = theta[..., 0].unsqueeze(-1)
        log10_A_peak = theta[..., 1].unsqueeze(-1)
        return omega_bubble_peak(f, log10_f_peak, log10_A_peak)

    def default_prior_spec(self) -> dict:
        """Realistic signals LISA can detect.

        No spectrum with `log10_A_peak < -12.72` reaches the LISA power-law
        sensitivity curve (SNR = 10) at any `f_peak`, so -13 keeps signals just
        below it; -9 excludes unrealistically loud ones.
        """
        return {
            "log10_f_peak": {"dist": "uniform", "low": -4.5, "high": -0.5},
            "log10_A_peak": {"dist": "uniform", "low": -13.0, "high": -9.0},
        }
