"""Batched signal+noise simulator.

GPU-batched PyTorch implementation of the chi-square-like mock-data
generator the active pipeline actually trains on. For one draw of
`theta = (theta_signal, theta_foregrounds, P, A)` (column layout owned by
`model.SpectralModel`), every data point is the mean over `N_CHUNK` data
chunks of the measured power in that chunk: for a zero-mean Gaussian process
with expected power `S`, one chunk measures `S * (eps1**2 + eps2**2) / 2`
(eps standard normal, i.e. `S * Exp(1)`).
`Omega_sky` is the 1stOPhT signal plus every active foreground
(`SpectralModel.omega_sky`): the foregrounds are additional stochastic sky
components, so they enter exactly where the signal does. (Summing the spectra
and drawing once is exact: a sum of independent zero-mean Gaussian sky
components is itself Gaussian with the summed variance.) With no foregrounds
configured this is just `Omega_GW`. `config.simulator.noise_model` picks how
sky and noise combine:

- `"separate"` (arXiv:2309.08430 eqs. (3.3)-(3.5); the default when the key is
  absent, so older runs keep their simulator):
  1. sky draws `c_signal` (`c2` in the original) with power `Omega_sky`,
     **shared** -- the exact same tensor -- between the AA and TT channels;
  2. **AA**: noise draws `c_noise` with power `Omega_noiseh2_AA(f, L, c, P, A)`;
     `Data_AA = mean(c_signal + c_noise, over the N_CHUNK axis)`;
  3. **TT**: identical, with `Omega_noiseh2_TT`, reusing `c_signal`.
  Squaring sky and noise separately leaves out the cross term `2 Re(s n*)` of
  the measured `|s + n|**2`: same mean, but per-chunk variance
  `Omega_sky**2 + Omega_noise**2` instead of `(Omega_sky + Omega_noise)**2`.
- `"combined"`: per channel, independent draws with the total power
  `Omega_sky + Omega_noiseh2_<ch>` -- the exact statistics of `|s + n|**2`
  for independent Gaussian sky and noise, and the variance the Nautilus
  likelihood (`run_mcmc.py`) assumes. The AA and TT sky realizations are
  independent (their cross-spectrum vanishes for an isotropic background).

Then `x = concat([log10(Data_AA), log10(Data_TT)])`.

`Simulator` batches this over the parameter dimension too -- the original
processes one `theta` at a time -- and chunks internally over
`config.simulator.simulation_batch_size` so callers may pass arbitrarily large
`theta` batches (e.g. an entire sequential-SNPE round's `proposal.sample((N,))`)
without managing GPU memory themselves.

Precision (matters for *exact* fidelity, not just "close enough"):
`model.omega_sky`/`noise.Omega_noiseh2_*` are evaluated in `float64`. This is
NOT a few-ULP nicety: `noise_Pacc`/`noise_Pims`'s intermediate products reach
~1e-54 at the low-frequency end of the grid (`f ~ 3e-5 Hz`) -- deep below
`float32`'s subnormal floor (~1e-45) -- so evaluating the noise spectrum with
a `float32` grid silently zeroes out ~40% of `Omega_noiseh2_TT`'s bins
(verified numerically), corrupting both the simulated training data and any
`float64` likelihood (e.g. `run_mcmc.py`) evaluated against it. Only
`std_signal`/`std_noise` -- the `sqrt(Omega_*)` actually multiplying the
`(N_CHUNK,)` Gaussian draws -- are cast down to `float32` for the
GPU-resident random-number combination ("separate"; with "combined" the
`sqrt` of the float64 sum `Omega_sky + Omega_noise`), i.e. signal/noise spectra are
computed in float64 and only the final noise-realization draw is cast to
float32.

In `legacy_full_resolution_with_binning` mode (opt-in), `Data_AA`/
`Data_TT` are additionally inverse-noise-weighted-coarse-grained before the
final `log10` -- including the apparent AA-weight-reused-for-TT quirk (see
`_legacy_coarse_grain` and `frequency_grid`'s module docstring). That mode
cannot batch across samples (the full-resolution combination needs
`(n_eval=499971, N_CHUNK)` float32 tensors per draw, ~188 MB each) and is
therefore processed one sample at a time -- orders of magnitude slower, kept
only to reproduce/compare against historical results.
"""
from __future__ import annotations

import math
import warnings
from typing import Optional

import h5py
import torch
from tqdm.auto import tqdm

from . import config as config_mod
from . import constants, noise, paths
from .frequency_grid import FrequencyGrid, coarse_grain
from .model import SpectralModel

NOISE_MODELS = ("separate", "combined")   # `config.simulator.noise_model`, see the module docstring


def resolve_device(device_spec: str) -> torch.device:
    """`"auto"` -> `cuda` if available else `cpu`; any other spec passes through to `torch.device`."""
    if device_spec == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_spec)


class Simulator:
    """Callable `simulator(theta) -> x`; see the module docstring for the procedure.

    `theta`: `(B, len(model.param_names))` float32, columns ordered as
    `model.param_names` (the template's signal parameters, then each active
    foreground's, then the LISA noise parameters `P`, `A` -- this order is
    authoritative package-wide, see `model.SpectralModel`).

    `x`: `(B, 2 * frequency_grid.data_length)` float32,
    `[log10(Data_AA) | log10(Data_TT)]`.
    """

    def __init__(self, config, model: SpectralModel, frequency_grid: FrequencyGrid, device: Optional[torch.device] = None):
        self.config = config
        self.model = model
        self.grid = frequency_grid
        self.n_chunk = constants.N_CHUNK
        self.device = device if device is not None else resolve_device(config.simulator.device)
        self.simulation_batch_size = config.simulator.simulation_batch_size
        self.noise_model = config.simulator.noise_model
        if self.noise_model not in NOISE_MODELS:
            raise ValueError(f"simulator.noise_model {self.noise_model!r}; expected one of {NOISE_MODELS}")
        self.show_progress = True
        # float64, NOT float32 (see module docstring): `model.omega_sky`/`noise.Omega_noiseh2_*`
        # are evaluated on this grid, and their intermediate terms underflow float32's subnormal
        # range at the low-frequency end. Only the standard deviations get cast to float32, in
        # `_chunk_power_draws`, right before the random-number combination.
        self.f = frequency_grid.f_eval.to(device=self.device, dtype=torch.float64)
        if frequency_grid.legacy_binning is not None:
            warnings.warn(
                "Simulator is running in legacy_full_resolution_with_binning mode: "
                "generation falls back to one-sample-at-a-time processing on a "
                f"{self.f.shape[0]}-point grid -- orders of magnitude slower than the "
                "default precomputed_1000bin mode. Use this only to reproduce/compare "
                "against historical results, not for active SNPE training.",
                stacklevel=2,
            )

    @property
    def data_length(self) -> int:
        """Length of `x`'s last axis (`2 * frequency_grid.data_length`, one channel each)."""
        return 2 * self.grid.data_length

    def __call__(self, theta: torch.Tensor, generator: Optional[torch.Generator] = None) -> torch.Tensor:
        """Simulate `x` for a batch of `theta`, chunked internally over `simulation_batch_size`.

        `generator`: optional `torch.Generator` (on `self.device`) for
        reproducible draws -- threaded through to every `torch.randn` call.
        Used by `generate_or_load_mock_observation` to fix the noise
        realization; left `None` (the global RNG) for normal SNPE simulation,
        where individual-draw reproducibility doesn't matter.
        """
        chunks = theta.split(self.simulation_batch_size, dim=0)
        outputs = [
            # float64 in: `theta` feeds `model.omega_sky`/`noise.Omega_noiseh2_*`
            # (see module docstring); `_simulate_chunk` casts back to float32 for the random draws.
            self._simulate_chunk(chunk.to(device=self.device, dtype=torch.float64), generator)
            for chunk in tqdm(chunks, desc="simulating", disable=not self.show_progress)
        ]
        return torch.cat(outputs, dim=0)

    def _randn(self, shape, generator: Optional[torch.Generator]) -> torch.Tensor:
        if generator is None:
            return torch.randn(shape, device=self.device, dtype=torch.float32)
        return torch.randn(shape, device=self.device, dtype=torch.float32, generator=generator)

    def _simulate_chunk(self, theta: torch.Tensor, generator: Optional[torch.Generator]) -> torch.Tensor:
        """One internally-batched pass of the chi-square-like generator over `theta: (B, ...)` (float64)."""
        P, A = self.model.noise_params(theta)  # (B, 1) each
        f = self.f
        # signal + foregrounds and the noise, all evaluated in float64 (see module docstring)
        Omega_sky = self.model.omega_sky(f, theta)  # (B, F)
        Omega_noise_AA = noise.Omega_noiseh2_AA(f, constants.LISA_ARM_LENGTH, constants.SPEED_OF_LIGHT, P, A)
        Omega_noise_TT = noise.Omega_noiseh2_TT(f, constants.LISA_ARM_LENGTH, constants.SPEED_OF_LIGHT, P, A)

        # Linear-scale data (B, F); log10 deferred (legacy mode coarse-grains first).
        if self.noise_model == "separate":
            c_signal = self._chunk_power_draws(Omega_sky, generator)  # drawn ONCE, reused for AA and TT
            Data_AA = (c_signal + self._chunk_power_draws(Omega_noise_AA, generator)).mean(dim=-1)
            Data_TT = (c_signal + self._chunk_power_draws(Omega_noise_TT, generator)).mean(dim=-1)
        else:  # "combined"
            Data_AA = self._chunk_power_draws(Omega_sky + Omega_noise_AA, generator).mean(dim=-1)
            Data_TT = self._chunk_power_draws(Omega_sky + Omega_noise_TT, generator).mean(dim=-1)

        if self.grid.legacy_binning is not None:
            Data_AA = self._legacy_coarse_grain(Data_AA, P, A)
            Data_TT = self._legacy_coarse_grain(Data_TT, P, A)

        return torch.cat([torch.log10(Data_AA), torch.log10(Data_TT)], dim=-1)

    def _chunk_power_draws(self, power: torch.Tensor, generator: Optional[torch.Generator]) -> torch.Tensor:
        """`(B, F, N_CHUNK)` float32 draws `power * (eps1**2 + eps2**2) / 2` for float64 `power: (B, F)`.

        Only `sqrt(power)` -- the factor actually multiplying the float32 Gaussian draws -- is cast
        down, mirroring the original's Float64-physics-then-Float32-randn split.
        """
        std = torch.sqrt(power).unsqueeze(-1).to(torch.float32)  # (B, F, 1)
        shape = (*power.shape, self.n_chunk)
        eps1 = std * self._randn(shape, generator)
        eps2 = std * self._randn(shape, generator)
        return (eps1**2 + eps2**2) / 2

    def _legacy_coarse_grain(self, Data: torch.Tensor, P: torch.Tensor, A: torch.Tensor) -> torch.Tensor:
        """Inverse-noise-weighted coarse-graining of linear-scale `Data`.

        NOTE -- preserved quirk: the coarse-graining weight is computed from
        `Omega_noiseh2_AA` for *both* the AA and the TT channel, an apparent
        copy-paste bug. The weight is therefore identical for both channels
        (and so computed only once, here, regardless of which channel's
        `Data` is passed in) -- this is intentionally kept as-is rather than
        corrected, since changing it would alter the simulator's output
        distribution (see also `frequency_grid`'s module docstring).

        Computed in float64: `f_filtered`, `P`/`A`, and the bin accumulators
        are all kept in float64. Near `f ~ 3e-3 Hz`, `Omega_noiseh2_AA` passes
        through intermediate terms (`noise_Pacc`/`noise_Pims` ~ 1e-54) deep in
        float32's subnormal range -- computing it in float32 silently
        underflows to exactly `0.0`, poisoning the weighted average with
        `inf`/`nan` (the same failure mode `_simulate_chunk` avoids by
        keeping `f`/`P`/`A` in float64 throughout, see the module docstring).
        `P`/`A` already arrive here as float64 (sliced from `_simulate_chunk`'s
        float64 `theta`). Only the final reciprocal -- a well-behaved `~1e11`
        value -- is cast down to `Data`'s dtype, for `coarse_grain`'s `index_add_`.
        """
        legacy_binning = self.grid.legacy_binning
        f_filtered = legacy_binning.f_filtered.to(device=self.device)  # float64, see docstring
        inv_noise_weight = 1.0 / noise.Omega_noiseh2_AA(
            f_filtered, constants.LISA_ARM_LENGTH, constants.SPEED_OF_LIGHT, P, A
        )
        return coarse_grain(legacy_binning, Data, inv_noise_weight.to(Data.dtype))


def generate_or_load_mock_observation(config, simulator: Simulator):
    """Build (or load) the one shared, seed-fixed mock observation `x_o` at `config.fiducials`.

    `run_sequential_sbi.py` (rounds >= 1), `run_mcmc.py`, and
    `plot_results.py` all call this -- guaranteeing they target the *exact
    same* noisy realization regardless of which runs first, which is what
    makes an apples-to-apples MCMC-vs-SBI posterior comparison meaningful
    (each original notebook independently generated-or-loaded its own mock
    observation at the same fiducials; this formalizes that into one shared,
    idempotent helper backed by `outputs/<run_name>/mock_observation.h5`).

    Returns `(x_o, theta_fiducial)`, both `(1, ...)` float32 tensors on
    `simulator.device` (`theta_fiducial`'s columns ordered as
    `simulator.model.param_names`). Raises `ValueError` if a previously-saved
    mock observation under this `run_name` was built from a different seed or
    fiducials -- or a different set of parameters, e.g. after enabling
    foregrounds, or a different `simulator.noise_model` -- than the active
    config (most likely a stale `run_name` reuse).

    With `config.mock_observation.reuse_from_run` set, `x_o` is copied from
    that run's `mock_observation.h5` instead of simulated (after checking it
    describes the same data, see `_reused_mock_observation`), so runs in
    different parametrizations fit the *identical* realization. Simulating
    it again from the same seed would not guarantee that: the GPU RNG stream
    can differ across GPU models and torch versions.
    """
    names = simulator.model.param_names
    theta_fiducial = torch.tensor([[float(config.fiducials[name]) for name in names]], dtype=torch.float32)
    path = paths.OUTPUTS_DIR / config.run_name / "mock_observation.h5"

    if path.exists():
        with h5py.File(path, "r") as fh:
            x_o = torch.as_tensor(fh["x_o"][...], dtype=torch.float32)
            stored_theta = torch.as_tensor(fh["theta_fiducial"][...], dtype=torch.float32)
            stored_seed = int(fh.attrs["seed"])
            stored_source = fh.attrs.get("reused_from_run", "")
            stored_noise_model = fh.attrs.get("noise_model", "separate")   # files written before the option existed
        same_theta = stored_theta.shape == theta_fiducial.shape and torch.allclose(stored_theta, theta_fiducial)
        same_source = stored_source == (config.mock_observation.reuse_from_run or "")
        same_noise_model = stored_noise_model == config.simulator.noise_model
        if stored_seed != int(config.mock_observation.seed) or not same_theta or not same_source or not same_noise_model:
            raise ValueError(
                f"{path} holds a mock observation built from a different seed/fiducials/source run/noise model "
                f"than the active config (seed {stored_seed} vs {config.mock_observation.seed}; "
                f"theta_fiducial {stored_theta.tolist()} vs {theta_fiducial.tolist()}; "
                f"reused_from_run {stored_source!r} vs {config.mock_observation.reuse_from_run!r}; "
                f"noise_model {stored_noise_model!r} vs {config.simulator.noise_model!r}). "
                "Delete it, or pick a different run_name, to regenerate from the new config."
            )
        return x_o.to(simulator.device), stored_theta.to(simulator.device)

    if config.mock_observation.reuse_from_run is not None:
        x_o = _reused_mock_observation(config, names).to(simulator.device)
    else:
        generator = torch.Generator(device=simulator.device).manual_seed(int(config.mock_observation.seed))
        x_o = simulator(theta_fiducial, generator=generator)

    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, "w") as fh:
        fh.create_dataset("x_o", data=x_o.detach().cpu().numpy())
        fh.create_dataset("theta_fiducial", data=theta_fiducial.numpy())
        fh.attrs["seed"] = int(config.mock_observation.seed)
        fh.attrs["noise_model"] = config.simulator.noise_model
        if config.mock_observation.reuse_from_run is not None:
            fh.attrs["reused_from_run"] = config.mock_observation.reuse_from_run
    return x_o, theta_fiducial.to(simulator.device)


def _reused_mock_observation(config, names: list[str]) -> torch.Tensor:
    """`x_o` of run `config.mock_observation.reuse_from_run`, after checking it describes the same data.

    That run's seed, frequency grid, foregrounds, noise model, and fiducials must match
    the active config's -- fiducials compared in the active parametrization
    (`names`), which `config.load_config` derives for the other run where
    needed (e.g. its peak fiducials from its cosmo ones).
    """
    source_dir = paths.OUTPUTS_DIR / config.mock_observation.reuse_from_run
    source = config_mod.load_config(source_dir / "config_used.yaml")
    mismatches = [
        field for field in ("mock_observation.seed", "frequency_grid", "foregrounds", "simulator.noise_model")
        if _nested_attr(source, field) != _nested_attr(config, field)
    ]
    for name in names:
        theirs = source.fiducials.get(name)
        if theirs is None or not math.isclose(theirs, config.fiducials[name], rel_tol=1e-9, abs_tol=1e-9):
            mismatches.append(f"fiducials[{name!r}] ({config.fiducials[name]} vs {theirs})")
    if mismatches:
        raise ValueError(
            f"mock_observation.reuse_from_run={config.mock_observation.reuse_from_run!r} "
            f"describes different data than the active config: {mismatches}"
        )
    with h5py.File(source_dir / "mock_observation.h5", "r") as fh:
        return torch.as_tensor(fh["x_o"][...], dtype=torch.float32)


def _nested_attr(obj, dotted: str):
    for attr in dotted.split("."):
        obj = getattr(obj, attr)
    return obj
