"""Frequency-grid construction (req #6: no coarse-graining by default).

Two modes, selected by `config.frequency_grid.mode`:

- **`precomputed_1000bin`** (default): load one of the precomputed 1000-point
  grids shipped in `data/frequency_grids/` (`f_1000bins_Unif.dat` or
  `f_1000bins_nonUnif_alpha0p75.dat`). The simulator evaluates signal+noise
  *directly* on this grid -- no coarse-graining -- so a draw has
  `data_length = n_freq = 1000` per channel (`x` has length `2 * 1000 =
  2000`). This is the grid `different_signals_newbin` is actually run on by
  the active pipeline.

- **`legacy_full_resolution_with_binning`** (opt-in, slow): reproduces the
  older `different_signals_train` procedure -- evaluate on the full
  `f = range(3e-5, 0.5, step=1e-6)` grid (499971 points), then
  inverse-noise-weighted-average the points above ~0.003 Hz into 1000 log
  bins, keeping the first 2970 points at full resolution
  (`data_length = 2970 + 1000 = 3970` per channel, `x` has length `7940`).
  Ported faithfully from `useful_functions.binning` +
  `different_signals_train` (different_signals.jl:835-925), **including** an
  apparent bug: the TT-channel coarse-graining weights are computed from
  `Omega_noiseh2_AA` rather than `Omega_noiseh2_TT` (different_signals.jl:914)
  -- preserved rather than "fixed" per req #8's identical-physics mandate
  (flag it for the user if they want it changed). Requires a per-sample
  generation strategy (the full-resolution chi-square combination does not
  fit a large batch in memory) and is therefore much slower than the default
  -- kept only so historical results can be reproduced/compared, not for
  active SNPE training.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
import torch

from .paths import DATA_DIR

# Fixed by the original driver scripts' `f = range(start=3e-5, stop=0.5, step=1e-6)`
# and by `useful_functions.binning`'s hard-coded `f[2971:end]` split (Julia
# 1-indexed -- `2970` below is its 0-indexed equivalent: `f[2970:]` in Python).
_LEGACY_FULL_GRID_START = 3.0e-5
_LEGACY_FULL_GRID_STOP = 0.5
_LEGACY_FULL_GRID_LENGTH = 499_971  # (stop - start) / step + 1, with step = 1e-6
_LEGACY_HEAD_LENGTH = 2970
_LEGACY_N_BINS = 1000


@dataclass(frozen=True)
class LegacyBinning:
    """Coarse-graining assignment for `mode="legacy_full_resolution_with_binning"`.

    Depends only on the frequency grid (not on any simulated sample), so it
    is built once and reused for every draw. Restricted to the `(f_filtered,
    bin_index)` pair that the bubble-collision generator (`zBroken_powerlaw`)
    actually consumes -- `useful_functions.binning` also returns `idx_26`/
    `logbins_26`, but those feed only the *other* signal-type generators
    (`zPowerLaw`/`zPeak`/`zWiggly`/...), which are out of scope (req #5).
    """

    f_filtered: torch.Tensor  # (n_filtered,) = f[n_head:], float64
    bin_index: torch.Tensor  # (n_filtered,) int64 in [0, n_bins) -- 0-indexed bin assignment
    n_bins: int
    n_head: int


@dataclass(frozen=True)
class FrequencyGrid:
    """The grid the simulator evaluates spectra on, plus the resulting output layout."""

    mode: str
    f_eval: torch.Tensor  # (n_eval,) frequencies [Hz] passed to template.omega_gw / noise.Omega_noiseh2_*
    data_length: int  # length of ONE channel's output; x = concat([AA, TT]) has length 2 * data_length
    legacy_binning: Optional[LegacyBinning] = None


def _load_precomputed_grid(filename: str) -> torch.Tensor:
    path = DATA_DIR / "frequency_grids" / filename
    return torch.as_tensor(np.loadtxt(path), dtype=torch.float32)


def _build_legacy_full_grid() -> torch.Tensor:
    """The full-resolution grid `range(3e-5, 0.5, step=1e-6)` (499971 points).

    `np.linspace(start, stop, n)` with `n = (stop - start)/step + 1 = 499971`
    lands exactly on `stop`, matching Julia's inclusive `start:step:stop`.
    """
    f = np.linspace(_LEGACY_FULL_GRID_START, _LEGACY_FULL_GRID_STOP, _LEGACY_FULL_GRID_LENGTH)
    return torch.as_tensor(f, dtype=torch.float64)


def _build_legacy_binning(f: torch.Tensor) -> LegacyBinning:
    """Port of `useful_functions.binning(f)` (lines 1-26), trimmed to `(f_filtered, idx)`.

    Julia (1-indexed source):
        f_filtered = f[2971:end]
        logbins    = 10 .^ range(log10(f[2971]), stop=log10(0.5), length=1000)
        idx        = [searchsortedlast(logbins, f_filtered[i]) for i in eachindex(f_filtered)]
        idx[1]     = 1

    `searchsortedlast(v, x)` returns "the index of the last element of `v`
    that is `<= x`" -- numerically the same integer as "the count of elements
    of `v` that are `<= x`", which is exactly `np.searchsorted(v, x,
    side='right')`. So the bin *labels* translate directly between the two
    conventions; only reusing them as 0-indexed array positions requires the
    final `- 1`.
    """
    f_np = f.numpy()
    f_filtered = f_np[_LEGACY_HEAD_LENGTH:]
    logbins = 10.0 ** np.linspace(np.log10(f_filtered[0]), np.log10(_LEGACY_FULL_GRID_STOP), _LEGACY_N_BINS)
    bin_index = np.searchsorted(logbins, f_filtered, side="right")
    bin_index[0] = 1  # Julia's `idx[1] = 1`: guards against sub-ULP `logbins[0] > f_filtered[0]` from the log/exp round-trip
    bin_index = bin_index - 1  # Julia's 1-indexed bin label -> 0-indexed array position
    return LegacyBinning(
        f_filtered=torch.as_tensor(f_filtered, dtype=torch.float64),
        bin_index=torch.as_tensor(bin_index, dtype=torch.int64),
        n_bins=_LEGACY_N_BINS,
        n_head=_LEGACY_HEAD_LENGTH,
    )


def get_frequency_grid(config) -> FrequencyGrid:
    """Build the `FrequencyGrid` selected by `config.frequency_grid.mode`."""
    mode = config.frequency_grid.mode
    if mode == "precomputed_1000bin":
        f_eval = _load_precomputed_grid(config.frequency_grid.precomputed_file)
        return FrequencyGrid(mode=mode, f_eval=f_eval, data_length=int(f_eval.shape[0]))
    if mode == "legacy_full_resolution_with_binning":
        f_eval = _build_legacy_full_grid()
        legacy_binning = _build_legacy_binning(f_eval)
        data_length = legacy_binning.n_head + legacy_binning.n_bins
        return FrequencyGrid(mode=mode, f_eval=f_eval, data_length=data_length, legacy_binning=legacy_binning)
    raise ValueError(
        f"Unknown frequency_grid.mode {mode!r}; "
        "expected 'precomputed_1000bin' or 'legacy_full_resolution_with_binning'"
    )


def coarse_grain(
    legacy_binning: LegacyBinning, data_full: torch.Tensor, inv_noise_weight_filtered: torch.Tensor
) -> torch.Tensor:
    """Inverse-noise-weighted average of `data_full` into `legacy_binning`'s bins.

    Vectorized port of the coarse-graining loop in `different_signals_train`
    (different_signals.jl:882-894, mirrored at :910-922 for the TT channel):
    each retained high-frequency point contributes `data * w` and `w` (with
    `w = 1/Omega_noise`) to its assigned bin; each bin is then the
    inverse-variance-weighted mean of the points inside it. The result is the
    first `n_head` points kept at full resolution, concatenated with the
    `n_bins` coarse-grained values -- length `n_head + n_bins` along the last
    axis.

    `data_full`: `(..., n_eval)`. `inv_noise_weight_filtered`: weights for the
    `f_filtered = f_eval[n_head:]` region only -- i.e. already the same length
    as `data_filtered = data_full[..., n_head:]` (and broadcastable to its
    batch shape) -- the caller decides what weight definition to pass in (see
    the AA/TT-weight note in `simulator.py` for the preserved quirk); this
    avoids computing+discarding weights for the `n_head` region.
    """
    n_head, n_bins = legacy_binning.n_head, legacy_binning.n_bins
    bin_index = legacy_binning.bin_index.to(device=data_full.device)

    head = data_full[..., :n_head]
    data_filtered = data_full[..., n_head:]
    weight_filtered = inv_noise_weight_filtered.expand_as(data_filtered)

    accum_shape = (*data_full.shape[:-1], n_bins)
    weight_norm = data_full.new_zeros(accum_shape).index_add_(-1, bin_index, weight_filtered)
    weighted_data = data_full.new_zeros(accum_shape).index_add_(-1, bin_index, data_filtered * weight_filtered)
    return torch.cat([head, weighted_data / weight_norm], dim=-1)
