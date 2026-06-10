#!/usr/bin/env python
"""Nested-sampling (Nautilus) cross-check for the sequential-NPE posterior.

Faithful port of `MCMC_bubbles.ipynb`'s likelihood and sampler setup --
`log_likelihood` is the (1/3 Gaussian + 2/3 log-normal) chi-square-like
mixture from arXiv:2309.08430 eqs. 3.10-3.12 (see
`_gaussian_lognormal_mixture_log_likelihood`) -- but built generically
against `template`/`noise`/`config.priors` so it adapts to any registered
template, and targets the *same shared* mock observation
(`simulator.generate_or_load_mock_observation`) that `run_sequential_sbi.py`
and `plot_results.py` use, so the resulting `nautilus_samples.npz` is directly
comparable to the SBI posterior in `plot_results.py corner --compare-mcmc`.

Usage (cluster-launchable, no interactive prompts):
    python scripts/run_mcmc.py --config config/default_config.yaml [--n-live 2000]
"""
from __future__ import annotations

import argparse

import nautilus
import numpy as np
import torch
from scipy.stats import norm

from sbi1opht import config as config_mod
from sbi1opht import constants, noise, paths
from sbi1opht.frequency_grid import get_frequency_grid
from sbi1opht.prior import prior_param_names
from sbi1opht.simulator import Simulator, generate_or_load_mock_observation, resolve_device
from sbi1opht.templates import get_template


def _build_nautilus_prior(config, param_names):
    """Translate `config.priors` into a `nautilus.Prior` (port of `MCMC_bubbles.ipynb` cell 9).

    Same `{dist: "uniform"|"normal", ...}` schema `prior.build_prior` reads --
    `nautilus.Prior.add_parameter` just wants the family expressed differently
    (`dist=(low, high)` for uniform, `dist=scipy.stats.norm(loc=, scale=)` for
    normal) -- so both priors are guaranteed to describe the same distributions.
    """
    prior = nautilus.Prior()
    for name in param_names:
        spec = config.priors[name]
        family = spec["dist"]
        if family == "uniform":
            prior.add_parameter(name, dist=(float(spec["low"]), float(spec["high"])))
        elif family == "normal":
            prior.add_parameter(name, dist=norm(loc=float(spec["loc"]), scale=float(spec["scale"])))
        else:
            raise ValueError(f"Unknown prior family {family!r} for {name!r}; expected 'uniform' or 'normal'")
    return prior


def _eval_omega_gw(template, f64, theta_signal):
    """`template.omega_gw` for one parameter vector, in float64 -- see module docstring's precision note."""
    theta_t = torch.as_tensor(theta_signal, dtype=torch.float64).reshape(1, -1)
    return template.omega_gw(f64, theta_t).squeeze(0).numpy()


def _eval_omega_noise(omega_noise_fn, f64, P, A):
    P_t = torch.as_tensor([[P]], dtype=torch.float64)
    A_t = torch.as_tensor([[A]], dtype=torch.float64)
    return omega_noise_fn(f64, constants.LISA_ARM_LENGTH, constants.SPEED_OF_LIGHT, P_t, A_t).squeeze(0).numpy()


def _gaussian_lognormal_mixture_log_likelihood(Omega_GW, Omega_noise, D):
    """One channel's (1/3 Gaussian + 2/3 log-normal) chi-square-like log-likelihood (arXiv:2309.08430 eqs. 3.10-3.12).

    `Omega_GW`/`Omega_noise`/`D` (linear-scale data): `(n_freq,)`. Verbatim
    arithmetic from `MCMC_bubbles.ipynb` cell 10, factored per-channel --
    `log_like = (1/3) log_G + (2/3) log_LN` distributes linearly over the
    `AA + TT` sum the original computes directly, so `f(AA) + f(TT)` here
    equals the original's combined `log_like` exactly.

    Drops the original's `num_per_bin` weight: in the active
    `precomputed_1000bin` mode it is `np.ones(1000)` (a no-op) -- the
    nontrivial weighting only arises in the legacy-binning mode, which the
    original flagged as an open methodological question ("leads to huge bias
    in the Aa and Ap posteriors... I should ask people or find reference MCMC
    codes to understand this better"). Out of scope here per req #8/#5: this
    ports the formula as used by the active (no-old-binning) pipeline, not
    the disputed legacy-binning variant.
    """
    Omega_total = Omega_noise + Omega_GW
    log_gaussian = -(constants.N_CHUNK / 2.0) * np.sum(((D - Omega_total) / Omega_total) ** 2)
    log_lognormal = -(constants.N_CHUNK / 2.0) * np.sum(np.log(Omega_total / D) ** 2)
    return log_gaussian / 3.0 + 2.0 * log_lognormal / 3.0


def _make_log_likelihood(template, f, x_o, param_names):
    """Build the `nautilus`-compatible `log_likelihood(param_dict) -> float` closure.

    Computed in `float64` (unlike `Simulator`'s training-time `float32`):
    this is a one-point-at-a-time CPU evaluation inside a nested-sampling
    loop -- precision costs nothing here, and matches what the original's
    `juliacall`-bridged `Omega_*` calls actually computed in (Julia's
    default `Float64`).

    `x_o`: `(1, 2*n_freq)` -- the shared mock observation, split into the
    `[log10(D_AA) | log10(D_TT)]` halves and exponentiated once, up front
    (the data is fixed; recomputing `10**log10_D*` on every likelihood call
    would be pure waste inside a nested-sampling loop that may call it
    hundreds of thousands of times).
    """
    n_sig = len(template.param_names)
    f64 = torch.as_tensor(f, dtype=torch.float64)

    log10_D = x_o.detach().cpu().numpy().reshape(-1)
    n_freq = log10_D.shape[0] // 2
    D_AA = 10.0 ** log10_D[:n_freq]
    D_TT = 10.0 ** log10_D[n_freq:]

    def log_likelihood(param_dict):
        theta = np.array([param_dict[name] for name in param_names])
        theta_signal, P, A = theta[:n_sig], theta[n_sig], theta[n_sig + 1]

        # Shared between AA/TT in the active (no-old-binning) procedure -- see
        # `different_signals_newbin` and `simulator.Simulator._simulate_chunk`.
        Omega_GW = _eval_omega_gw(template, f64, theta_signal)
        Omega_noise_AA = _eval_omega_noise(noise.Omega_noiseh2_AA, f64, P, A)
        Omega_noise_TT = _eval_omega_noise(noise.Omega_noiseh2_TT, f64, P, A)

        return (
            _gaussian_lognormal_mixture_log_likelihood(Omega_GW, Omega_noise_AA, D_AA)
            + _gaussian_lognormal_mixture_log_likelihood(Omega_GW, Omega_noise_TT, D_TT)
        )

    return log_likelihood


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True, help="Path to a YAML config (see config/default_config.yaml)")
    parser.add_argument("--n-live", type=int, default=2000, help="nautilus.Sampler n_live (default: 2000)")
    args = parser.parse_args()

    config = config_mod.load_config(args.config)
    template = get_template(config.template.name)
    grid = get_frequency_grid(config)
    device = resolve_device(config.simulator.device)
    simulator = Simulator(config, template, grid, device=device)
    param_names = prior_param_names(template)

    run_dir = paths.OUTPUTS_DIR / config.run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    config_mod.dump_config(config, run_dir / "config_used.yaml")

    x_o, _ = generate_or_load_mock_observation(config, simulator, template)
    print(f"mock observation: x_o shape {tuple(x_o.shape)} (run {config.run_name!r}, seed {config.mock_observation.seed})")

    prior = _build_nautilus_prior(config, param_names)
    log_likelihood = _make_log_likelihood(template, grid.f_eval, x_o, param_names)

    print(f"--- launching nautilus.Sampler(n_live={args.n_live}) over {param_names} ---")
    sampler = nautilus.Sampler(prior, log_likelihood, n_live=args.n_live)
    sampler.run(verbose=True)
    samples, log_w, log_l = sampler.posterior()

    mcmc_dir = run_dir / "mcmc"
    mcmc_dir.mkdir(parents=True, exist_ok=True)
    out_path = mcmc_dir / "nautilus_samples.npz"
    np.savez(out_path, samples=samples, log_w=log_w, log_l=log_l, param_names=np.array(param_names))
    print(f"\nwrote {samples.shape[0]} samples -> {out_path}")


if __name__ == "__main__":
    main()
