"""Analytic astrophysical foregrounds: galactic WDs, SOBHBs, extragalactic WDs.

Eqs. (5)-(9) of arXiv:2607.15219 (Sec. II.B). `f` is in Hz, the unit the
whole package works in, and every spectrum is evaluated in float64 like the
others the simulator combines (see `simulator.py`'s module docstring). Each
foreground has a single free parameter, its log10 amplitude, with the
Gaussian priors (mean = fiducial) of Table I of arXiv:2607.15219.
"""
from __future__ import annotations

import math

import torch

from .. import constants
from .base import ForegroundTemplate, register_foreground

# --- Galactic WD binaries, eqs. (5)-(7) ---
_WD_A1, _WD_B1 = -0.15, -2.72  # log10(f1/Hz) = a1 log10(T_obs/yr) + b1
_WD_AK, _WD_BK = -0.37, -2.49  # log10(fk/Hz) = ak log10(T_obs/yr) + bk
_WD_NU = 1.56
_WD_F2 = 6.7e-4  # [Hz]

# --- SOBHBs, eq. (8) ---
_SOBHB_F_REF = 1e-3  # [Hz]

# --- Extragalactic WD binaries, eq. (9) ---
_EXWD_B = 1.54e4  # [Hz^-3]
_EXWD_F_HAT = 7.2e-3  # [Hz]


def omega_wd(f, log10_A, T_obs_yr=constants.LISA_T_OBS_YR):
    """Galactic white-dwarf-binary foreground h^2 Omega_WD(f), eq. (5). `f` in Hz.

    The knee `fk` and the exponential cutoff `f1` both move down as the
    observation time grows (more binaries get resolved and subtracted).
    """
    log10_T_obs = math.log10(T_obs_yr)
    f1 = 10.0 ** (_WD_A1 * log10_T_obs + _WD_B1)
    fk = 10.0 ** (_WD_AK * log10_T_obs + _WD_BK)
    return (
        10.0**log10_A / 2 * f ** (2.0 / 3.0)
        * (1 + torch.tanh((fk - f) / _WD_F2))
        * torch.exp(-((f / f1) ** _WD_NU))
    )


def omega_sobhb(f, log10_A):
    """Stellar-origin black-hole-binary foreground h^2 Omega_SOBHB(f), eq. (8). `f` in Hz."""
    return 10.0**log10_A * (f / _SOBHB_F_REF) ** (2.0 / 3.0)


def omega_exwd(f, log10_A):
    """Extragalactic white-dwarf-binary foreground h^2 Omega_ExWD(f), eq. (9). `f` in Hz."""
    x = f / _EXWD_F_HAT
    return 10.0**log10_A * x**0.741 * (1 + x**4.15) ** (-0.255) * torch.exp(-_EXWD_B * f**3)


class _LogAmplitudeForeground(ForegroundTemplate):
    """A foreground whose only free parameter is its log10 amplitude; subclasses set `_omega`/`_prior`."""

    def omega_gw(self, f: torch.Tensor, theta: torch.Tensor) -> torch.Tensor:
        return self._omega(f, theta[..., 0].unsqueeze(-1))

    def default_prior_spec(self) -> dict:
        return {self.param_names[0]: dict(self._prior)}


@register_foreground
class WDForeground(_LogAmplitudeForeground):
    """Galactic white-dwarf binaries (Table I: log10 A_WD ~ N(-7.84, 0.21))."""

    name = "WD"
    display_name = "WDs"
    param_names = ["log10_A_WD"]
    param_labels = [r"\log_{10}A_{\rm WD}"]
    _omega = staticmethod(omega_wd)
    _prior = {"dist": "normal", "loc": -7.84, "scale": 0.21}


@register_foreground
class SOBHBForeground(_LogAmplitudeForeground):
    """Stellar-origin black-hole binaries (Table I: log10 A_SOBHB ~ N(-12.38, 0.34))."""

    name = "SOBHB"
    display_name = "SOBHBs"
    param_names = ["log10_A_SOBHB"]
    param_labels = [r"\log_{10}A_{\rm SOBHB}"]
    _omega = staticmethod(omega_sobhb)
    _prior = {"dist": "normal", "loc": -12.38, "scale": 0.34}


@register_foreground
class ExWDForeground(_LogAmplitudeForeground):
    """Extragalactic white-dwarf binaries (Table I: log10 A_ExWD ~ N(-11.06, 0.17))."""

    name = "ExWD"
    display_name = "ExWDs"
    param_names = ["log10_A_ExWD"]
    param_labels = [r"\log_{10}A_{\rm ExWD}"]
    _omega = staticmethod(omega_exwd)
    _prior = {"dist": "normal", "loc": -11.06, "scale": 0.17}
