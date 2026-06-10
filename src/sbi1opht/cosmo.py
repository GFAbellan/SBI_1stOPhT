"""Cosmological redshift factors: `Fhsqr`, `aHovera`.

1:1 port of `Fhsqr`/`aHovera` (different_signals.jl:13-27), including the
g*/g*S (Saikawa-Shirai) interpolation tables they depend on. These are
template-independent cosmology facts -- any 1stOPhT signal needs them --
so they live outside `templates/`.
"""
from __future__ import annotations

import numpy as np
import torch

from . import constants
from .paths import DATA_DIR


def _load_table(csv_path):
    """Load a Saikawa-Shirai g*/g*S table and sort it by the interpolation axis.

    The CSV header reads `"gstar","T/GeV"`, which is misleading: column 0 is
    actually log10(T/GeV) (range roughly [-8, 12]) and column 1 is the g*/g*S
    value (range roughly [3.4, 106]) -- confirmed numerically against how
    different_signals.jl consumes these tables (always as `gstar_itp(log10(T))`).
    Julia loads with `header=false, skipto=2`, i.e. skip the literal header row;
    mirrored here with `skiprows=1`.
    """
    table = np.loadtxt(csv_path, delimiter=",", skiprows=1)
    log10_T, value = table[:, 0], table[:, 1]
    order = np.argsort(log10_T)
    return (
        torch.as_tensor(log10_T[order], dtype=torch.float64),
        torch.as_tensor(value[order], dtype=torch.float64),
    )


_LOG10_T_GSTAR, _GSTAR_VALUE = _load_table(DATA_DIR / "gstar_SaikawaShirai.csv")
_LOG10_T_GSSTAR, _GSSTAR_VALUE = _load_table(DATA_DIR / "gSstar_SaikawaShirai.csv")


def _linear_interp_extrap(x_table: torch.Tensor, y_table: torch.Tensor, x_query: torch.Tensor) -> torch.Tensor:
    """Linear interpolation that *extrapolates linearly* outside the table range.

    Mirrors Julia's `extrapolate(interpolate((x,), y, Gridded(Linear())), Line())`
    boundary condition exactly: beyond the table edges, the line is continued
    using the slope of the nearest segment. `numpy`/`torch` built-in
    interpolation routines instead *clamp* outside the table range, which
    would silently diverge from the original for any T outside the tabulated
    range -- so this is a faithfulness-critical custom routine, not a
    convenience wrapper.
    """
    x_table = x_table.to(device=x_query.device, dtype=x_query.dtype)
    y_table = y_table.to(device=x_query.device, dtype=x_query.dtype)
    idx = torch.clamp(torch.searchsorted(x_table, x_query), 1, len(x_table) - 1)
    x0, x1 = x_table[idx - 1], x_table[idx]
    y0, y1 = y_table[idx - 1], y_table[idx]
    slope = (y1 - y0) / (x1 - x0)
    return y0 + slope * (x_query - x0)


def gstar(T: torch.Tensor) -> torch.Tensor:
    """Effective number of relativistic degrees of freedom g*(T). T in GeV."""
    return _linear_interp_extrap(_LOG10_T_GSTAR, _GSTAR_VALUE, torch.log10(T))


def gSstar(T: torch.Tensor) -> torch.Tensor:
    """Effective number of relativistic entropy d.o.f. g*S(T). T in GeV."""
    return _linear_interp_extrap(_LOG10_T_GSSTAR, _GSSTAR_VALUE, torch.log10(T))


def Fhsqr(T: torch.Tensor) -> torch.Tensor:
    """Redshift coefficient `h^2 (H_*/H_0)^2 (a_*/a_0)^4`.

    1:1 port of `Fhsqr` (different_signals.jl:13-19). T in GeV.
    """
    g_ref = constants.G_STAR_REF
    return 1.655e-5 * (gstar(T) / g_ref) * (g_ref / gSstar(T)) ** (4.0 / 3.0)


def aHovera(T: torch.Tensor) -> torch.Tensor:
    """Redshifted Hubble rate `a_* (H_*/a)` [Hz].

    1:1 port of `aHovera` (different_signals.jl:21-27). T in GeV.
    """
    g_ref = constants.G_STAR_REF
    return 2.423e-5 * (T / 100.0) * (gstar(T) / g_ref) ** 0.5 * (g_ref / gSstar(T)) ** (1.0 / 3.0)
