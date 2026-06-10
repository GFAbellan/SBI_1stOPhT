"""LISA TDI AA/TT instrument-noise model (model from arXiv:2009.11845).

Each function uses a consistent naming convention (snake_case), argument
order, and algebraic structure, so it can be audited by inspection. The
apparent redundancy (e.g. `2*pi*f*L/c` recomputed inside several functions,
`noise_Pacc`/`noise_Pims` recomputed inside `N_AA`/`N_TT`) is preserved
deliberately, keeping the structure close to the reference physics rather
than an "optimized" rewrite that could subtly diverge from it.

All functions are vectorized PyTorch and broadcast normally: `f` is typically
`(n_freq,)` while `P`/`A` (and `L`/`c`, when batched) are `(batch, 1)`,
yielding `(batch, n_freq)` outputs.
"""
from __future__ import annotations

import math

import torch


def noise_Pims(f, P, c):
    """Interferometric measurement-system noise PSD."""
    return P**2 * (10.0 ** (-12)) ** 2 * (1 + (2 * 10.0 ** (-3) / f) ** 4) * (2 * math.pi * f / c) ** 2


def noise_Pacc(f, A, c):
    """Test-mass single-link acceleration noise PSD."""
    return (
        A**2
        * (10.0 ** (-15)) ** 2
        * (1 + (0.4 * 10.0 ** (-3) / f) ** 2)
        * (1 + (f * 10.0**3 / 8) ** 4)
        * (1 / (2 * math.pi * f)) ** 4
        * (2 * math.pi * f / c) ** 2
    )


def R_tilde_AA(f, L, c):
    """AA-channel transfer-function envelope."""
    return 9 / 20 * 1 / (1 + 0.7 * (2 * math.pi * f * L / c) ** 2)


def R_tilde_TT(f, L, c):
    """TT-channel transfer-function envelope."""
    return 9 / 20 * (2 * math.pi * f * L / c) ** 6 / (1.8 * 10.0**3 + 0.7 * (2 * math.pi * f * L / c) ** 8)


def R_AA(f, L, c):
    """AA-channel response function."""
    return 16 * torch.sin(2 * math.pi * f * L / c) ** 2 * (2 * math.pi * f * L / c) ** 2 * R_tilde_AA(f, L, c)


def R_TT(f, L, c):
    """TT-channel response function."""
    return 16 * torch.sin(2 * math.pi * f * L / c) ** 2 * (2 * math.pi * f * L / c) ** 2 * R_tilde_TT(f, L, c)


def N_AA(f, P, A, L, c):
    """AA-channel noise PSD numerator.

    NOTE: this function takes argument order `(f, P, A, L, c)` -- unlike
    every sibling function here, which take `(f, L, c, P, A)`. Kept this way
    deliberately (it round-trips correctly through `Sn_AA`'s call below).
    """
    return (
        8
        * torch.sin(2 * math.pi * f * L / c) ** 2
        * (
            4 * (1 + torch.cos(2 * math.pi * f * L / c) + torch.cos(2 * math.pi * f * L / c) ** 2) * noise_Pacc(f, A, c)
            + (2 + torch.cos(2 * math.pi * f * L / c)) * noise_Pims(f, P, c)
        )
    )


def N_TT(f, L, c, P, A):
    """TT-channel noise PSD numerator."""
    return (
        16
        * torch.sin(2 * math.pi * f * L / c) ** 2
        * (
            2 * (1 - torch.cos(2 * math.pi * f * L / c)) ** 2 * noise_Pacc(f, A, c)
            + (1 - torch.cos(2 * math.pi * f * L / c)) * noise_Pims(f, P, c)
        )
    )


def Sn_AA(f, L, c, P, A):
    """AA-channel strain noise PSD.

    NOTE: calls `N_AA(f, P, A, L, c)` here -- reordering args to match
    `N_AA`'s declared `(f, P, A, L, c)` signature. Kept this way deliberately.
    """
    return N_AA(f, P, A, L, c) / R_AA(f, L, c)


def Sn_TT(f, L, c, P, A):
    """TT-channel strain noise PSD."""
    return N_TT(f, L, c, P, A) / R_TT(f, L, c)


def Omega_noiseh2_AA(f, L, c, P, A):
    """LISA AA-channel noise energy-density spectrum h^2 Omega_n."""
    return 4 * math.pi**2 * f**3 * Sn_AA(f, L, c, P, A) / (3 * (3.24 * 10.0 ** (-18)) ** 2)


def Omega_noiseh2_TT(f, L, c, P, A):
    """LISA TT-channel noise energy-density spectrum h^2 Omega_n."""
    return 4 * math.pi**2 * f**3 * Sn_TT(f, L, c, P, A) / (3 * (3.24 * 10.0 ** (-18)) ** 2)
