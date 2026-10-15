"""Tabulated astrophysical foregrounds: EMRIs (free amplitude) and MBHBs (fixed).

Both spectral shapes come from the HS-scenario tables of Ref. [27] of
arXiv:2607.15219 (eqs. 10-11), shipped under `data/foregrounds/`: column 3
of each table is Omega_GW, converted to h^2 Omega_GW with the paper's
h = 0.6789 (Sec. II.A) and interpolated linearly in log10-log10 space.

- **EMRI amplitude convention.** As in eq. (10) and Table I, `A_EMRI` is
  h^2 Omega_EMRI at f = 3 mHz, with the tabulated shape normalized to 1
  there -- so the config's fiducial/prior is Table I's `log10 A_EMRI =
  -11.34` verbatim. (The raw table itself gives
  `log10 h^2 Omega_tab(3 mHz) = -11.3386`.)
- **MBHB** is the tabulated spectrum as-is, with no free parameter (eq. 11
  and below it).
- **Outside the tables.** Above a table's last nonzero entry (the MBHB
  table is exactly zero for f > 4.07e-4 Hz) this returns 0, as the table
  says. Below its first frequency (1.07e-5 Hz, beneath every shipped grid)
  it holds the edge value.
"""
from __future__ import annotations

import numpy as np
import torch

from ..paths import DATA_DIR
from .base import ForegroundTemplate, register_foreground

FOREGROUND_DATA_DIR = DATA_DIR / "foregrounds"

# The paper's Hubble parameter (arXiv:2607.15219 Sec. II.A). With it, the
# tables reproduce the paper's quoted normalizations: h^2 Omega_EMRI(3 mHz)
# = 10^-11.34 and h^2 Omega_MBHB(1e-4 Hz) = 10^-11.97.
_LITTLE_H = 0.6789

_EMRI_F_REF = 3e-3  # [Hz] -- Table I's A_EMRI is h^2 Omega_EMRI at this frequency


def _load_table(filename):
    """`(log10 f, log10 h^2 Omega)` over a foreground table's strictly positive rows, as float64 tensors."""
    table = np.loadtxt(FOREGROUND_DATA_DIR / filename)
    f, h2_omega = table[:, 0], _LITTLE_H**2 * table[:, 3]
    positive = (f > 0) & (h2_omega > 0)
    return (
        torch.as_tensor(np.log10(f[positive]), dtype=torch.float64),
        torch.as_tensor(np.log10(h2_omega[positive]), dtype=torch.float64),
    )


def _loglog_interp(log10_f_table, log10_y_table, f):
    """Linear interpolation in log10-log10 space; edge value below the table, 0 above it (see module docstring)."""
    x_table = log10_f_table.to(device=f.device, dtype=f.dtype)
    y_table = log10_y_table.to(device=f.device, dtype=f.dtype)
    log10_f = torch.log10(f)
    idx = torch.clamp(torch.searchsorted(x_table, log10_f), 1, len(x_table) - 1)
    x0, x1 = x_table[idx - 1], x_table[idx]
    y0, y1 = y_table[idx - 1], y_table[idx]
    t = torch.clamp((log10_f - x0) / (x1 - x0), min=0.0)
    y = 10.0 ** (y0 + t * (y1 - y0))
    return torch.where(log10_f > x_table[-1], torch.zeros_like(y), y)


_EMRI_TABLE = _load_table("GWB_EMRI_LISA_HSscenario.dat")
_MBHB_TABLE = _load_table("GWB_MBHB_HS_LISA_HSscenario.dat")
_EMRI_NORM = float(_loglog_interp(*_EMRI_TABLE, torch.tensor(_EMRI_F_REF, dtype=torch.float64)))


def omega_emri(f, log10_A):
    """EMRI foreground h^2 Omega_EMRI(f) = A_EMRI * S_tab(f), with S_tab(3 mHz) = 1 (eq. 10). `f` in Hz."""
    return 10.0**log10_A * _loglog_interp(*_EMRI_TABLE, f) / _EMRI_NORM


def omega_mbhb(f):
    """MBHB foreground h^2 Omega_MBHB(f), the HS-scenario table as-is (eq. 11). `f` in Hz."""
    return _loglog_interp(*_MBHB_TABLE, f)


@register_foreground
class EMRIForeground(ForegroundTemplate):
    """Extreme-mass-ratio inspirals (Table I: log10 A_EMRI ~ N(-11.34, 0.5))."""

    name = "EMRI"
    display_name = "EMRIs"
    param_names = ["log10_A_EMRI"]
    param_labels = [r"\log_{10}A_{\rm EMRI}"]

    def omega_gw(self, f: torch.Tensor, theta: torch.Tensor) -> torch.Tensor:
        return omega_emri(f, theta[..., 0].unsqueeze(-1))

    def default_prior_spec(self) -> dict:
        return {"log10_A_EMRI": {"dist": "normal", "loc": -11.34, "scale": 0.5}}


@register_foreground
class MBHBForeground(ForegroundTemplate):
    """Massive black-hole binaries -- fixed to the tabulated HS spectrum, no free parameters (as in the paper)."""

    name = "MBHB"
    display_name = "MBHBs"
    param_names = []
    param_labels = []

    def omega_gw(self, f: torch.Tensor, theta: torch.Tensor) -> torch.Tensor:
        return omega_mbhb(f).expand(*theta.shape[:-1], f.shape[-1])

    def default_prior_spec(self) -> dict:
        return {}
