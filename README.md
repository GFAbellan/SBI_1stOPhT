# SBI_1stOPhT

Pure-Python sequential-NPE (SNPE) pipeline for reconstructing the LISA
stochastic gravitational-wave background (SGWB) sourced by 1st-order phase
transitions (1stOPhT) -- starting with the bubble-collision envelope template.

Everything here -- physics (signal template, LISA noise model,
cosmology), simulation, and SBI training -- is plain PyTorch/Python, and the
non-sequential NPE training loop is replaced by **sequential** NPE
(`sbi.inference.SNPE`/SNPE_C/APT). The bubble-collision posteriors are
extremely narrow relative to the prior, so non-sequential NPE wastes most of
its simulation budget far from the truth; sequential NPE concentrates each
round's simulations where the posterior mass for the actual observation
actually lives (`posterior.set_default_x(x_o)`).

The codebase is also built to extend cleanly: `src/sbi1opht/templates/` and
`src/sbi1opht/foregrounds/` are registry-based drop-in points for future
1stOPhT templates (sound waves, turbulence, ...) and astrophysical
foregrounds -- see [`templates/base.py`](src/sbi1opht/templates/base.py) and
[`foregrounds/base.py`](src/sbi1opht/foregrounds/base.py). The five LISA
foregrounds of [arXiv:2607.15219](https://arxiv.org/abs/2607.15219) are
built in (see "Astrophysical foregrounds" below).

## Layout

```
config/default_config.yaml   canonical, fully-commented config -- copy & edit, then --config your_copy.yaml
data/                        static inputs (frequency grids, g*/g*S tables, PLS curve, foregrounds/ tables) -- read-only
src/sbi1opht/                the installable package: physics + SBI machinery (see module docstrings)
scripts/                     4 cluster-launchable entry points (see "Running" below)
notebooks/                   Plot_signal_slider.ipynb -- interactive Omega_GW / data-vector explorer
jobs/                        job templates: htcondor/*.sub (HTCondor) and slurm/*.sh (SLURM)
outputs/<run_name>/          all run artifacts, namespaced by config.run_name (created on first run)
```

`outputs/<run_name>/` holds, per run: `config_used.yaml` (resolved-config
snapshot), `mock_observation.h5` (the one shared, seed-fixed mock
observation every script targets), `simulations/round_<k>/batch_*.h5` +
manifests, `posteriors/{posterior,inference}_round<k>.pkl` checkpoints,
`sbi-logs/` (TensorBoard event files), `mcmc/nautilus_samples.npz`, and
`plots/`.

## Setup

Requires Python >=3.11. Clone the repo and install in editable mode -- this
pulls in all required dependencies (`torch`, `sbi`, `nautilus-sampler`,
`h5py`, `getdist`, `tqdm`, `matplotlib`, `tensorboard`, `pyyaml`)
automatically:

```bash
pip install -e .
```

A CUDA-enabled `torch` build is recommended for the GPU-batched simulation
and training workflows, but is not required (`simulator.device: "auto"` in
the config falls back to CPU). If you need a specific CUDA version, install
`torch` separately first by following the instructions at
https://pytorch.org/get-started/locally/, then run `pip install -e .`.

## Configuration

Everything -- fiducial parameters, priors, frequency-grid mode, sequential-SNPE
schedule, storage/plotting options -- is driven by one YAML file; see
the fully-commented [`config/default_config.yaml`](config/default_config.yaml)
(its defaults reproduce the active pipeline's "narrow priors" configuration).
Copy it, edit `run_name` plus whatever else you need, and pass
`--config path/to/your_copy.yaml` to every script. Each run snapshots its
*resolved* config to `outputs/<run_name>/config_used.yaml`, so results stay
reproducible even if you later edit the source file.

By default `frequency_grid.mode: precomputed_1000bin` evaluates directly on
the precomputed 1000-bin grid (no coarse-graining, `data_length = 2000`);
`mode: legacy_full_resolution_with_binning` is available as an opt-in to
reproduce/compare against historical full-resolution results (orders of
magnitude slower -- see `simulator.py`'s module docstring).

`simulator.noise_model` sets how the sky signal and the instrument noise
combine in the power measured in each data chunk. `"combined"` (the default config) draws
each channel with the total power `Omega_sky + Omega_noise`, i.e. the
statistics of `|s + n|^2` that the Nautilus likelihood assumes.
`"separate"` squares sky and noise draws separately, with one sky draw shared
by AA and TT, as in arXiv:2309.08430 eqs. (3.3)-(3.5): same mean, but no
signal-noise cross term in the scatter. Configs without the key, i.e. all
runs made before the option existed, use `"separate"`.

### Training

Every round trains by default with `sbi1opht.fast_training`
(`training.trainer: "fast"`): the same network and losses as sbi's
`SNPE.train` (maximum likelihood in round 0, SNPE_C's atomic loss in later
rounds), but ~25x faster on a GPU -- it avoids nflows' CPU-GPU syncs and
replays each step's forward+backward as a CUDA graph -- and it decays the
learning rate when the validation log-prob plateaus. With the defaults
(batch 2048, learning rate 6e-4 halved after 10 stalled epochs down to 1e-5,
stop once 20 epochs gain < 0.005), 1M simulations train in ~7 min on an A100
and reach a higher validation log-prob than sbi's loop did in 3.5 h on an
H100. `trainer: "sbi"` restores sbi's loop.

### Astrophysical foregrounds

`foregrounds:` takes any subset (default `[]`, none) of the five foregrounds
of [arXiv:2607.15219](https://arxiv.org/abs/2607.15219), Sec. II.B:

| name    | source                                   | spectrum                     | free parameter (Table I fiducial / Gaussian prior) |
|---------|------------------------------------------|------------------------------|-----------------------------------------------------|
| `WD`    | galactic white-dwarf binaries            | analytic, eqs. (5)-(7)       | `log10_A_WD`: -7.84 / sigma 0.21                    |
| `SOBHB` | stellar-origin black-hole binaries       | analytic, eq. (8)            | `log10_A_SOBHB`: -12.38 / sigma 0.34                |
| `ExWD`  | extragalactic white-dwarf binaries       | analytic, eq. (9)            | `log10_A_ExWD`: -11.06 / sigma 0.17                 |
| `EMRI`  | extreme-mass-ratio inspirals             | tabulated, eq. (10)          | `log10_A_EMRI` (amplitude at 3 mHz): -11.34 / sigma 0.5 |
| `MBHB`  | massive black-hole binaries (HS scenario)| tabulated, eq. (11)          | none -- fixed to the table                          |

e.g. `foregrounds: [WD, SOBHB, ExWD, EMRI, MBHB]`. Each active foreground's
spectrum is added to the signal (`Omega_sky = Omega_GW + sum Omega_fg`) in
the simulator *and* in the Nautilus likelihood, and its parameters become
extra `theta` columns, ordered `[signal..., foreground..., P, A]` (see
`model.SpectralModel`). `default_config.yaml` already carries the Table I
fiducials and priors for all four free amplitudes; entries for foregrounds
not listed under `foregrounds:` are ignored, so switching foregrounds on or
off means editing only that list. The tabulated spectra live in
`data/foregrounds/`. To sanity-check the injected spectra before a run:
`plot_results.py signal-bands --config cfg.yaml` (no `--posterior`).

### Peak parametrization

The bubble-envelope spectrum depends on its three cosmological parameters
only through two combinations: the frequency and height of its maximum. With
`template.parametrization: peak` (default `cosmo`), SBI and Nautilus sample
those two directly, `log10_f_peak` [Hz] and `log10_A_peak` (h^2 Omega_GW at
the maximum), instead of the thin, sharp-edged line the cosmo posterior lies
on:

```
log10 f_peak = log10[a(T) * (f_b/beta) * x_p] + log10(beta/H)
log10 A_peak = log10[F(T) * delta * S_p]      + 2 log10(kappa alpha/(1+alpha)) - 2 log10(beta/H)
```

with `a = cosmo.aHovera`, `F = cosmo.Fhsqr` (both via g*(T), g*S(T)), the
peak at `x_p = f_peak/f_b = (-n1/n2)^(1/a1) = 1.713885` and the shape factor
there `S_p = 1.308221` (see `templates/bubbles.py`).

Either way, the other coordinates are available as derived constraints
(`sbi1opht.derived`). Cosmo to peak is exact per sample. Peak to cosmo is
one-to-many, since any T on the degeneracy line gives the same spectrum: it
draws `log10_T` uniformly over its prior range, solves for the other two, and
keeps solutions inside the cosmo prior box. That box comes from the cosmo
`uniform` entries kept under `priors:` in a peak config. Because the change of
variables has a constant Jacobian, this reproduces exactly the posterior a
cosmo run with that box prior would give, provided the peak prior contains
the posterior. To fit the identical data as an existing run, set
`mock_observation.reuse_from_run: <run_name>` (its seed, grid and fiducials
must match).

## Running

All four scripts are plain `argparse` CLIs -- no interactive prompts, safe to
launch via HTCondor or SLURM (templates in `jobs/`, see below).

**1. Sequential SBI (primary workflow)** -- runs the whole multi-round
generation+training loop (sequential NPE is intrinsically interleaved: round
`k`'s simulations are drawn from round `k-1`'s posterior, so they can't be
split into independent batch steps beyond round 0):

```bash
python scripts/run_sequential_sbi.py --config config/default_config.yaml
# interrupted by a wall-time limit? resume from the last completed round's checkpoint:
python scripts/run_sequential_sbi.py --config config/default_config.yaml --resume-from-round 3
```

**2. Standalone simulation generation** -- a general prior-sampling tool,
independently useful for held-out evaluation/validation sets, debugging the
simulator, or future non-sequential baselines (the sequential loop above
generates its own per-round batches inline):

```bash
python scripts/generate_simulations.py --config config/default_config.yaml \
    --n-simulations 10000 [--label eval_set] [--seed 0]
```

**3. MCMC cross-check** -- nested sampling (Nautilus) over the *same* shared,
seed-fixed mock observation, for an apples-to-apples comparison with the SBI
posterior:

```bash
python scripts/run_mcmc.py --config config/default_config.yaml [--n-live 2000]
```

**4. Plotting** -- subcommands sharing config/model/posterior loading,
writing to `outputs/<run_name>/plots/`:

```bash
python scripts/plot_results.py corner        --config cfg.yaml --posterior posteriors/posterior_round4.pkl [--compare-mcmc mcmc/nautilus_samples.npz] [--param-space cosmo|peak]
python scripts/plot_results.py compare       [--runs <run_name> ...] [--mcmc-from <run_name> ...] --param-space cosmo|peak [--labels ...] [--mcmc-labels ...]
python scripts/plot_results.py corner-rounds --config cfg.yaml [--rounds 0 1 2 3]
python scripts/plot_results.py loss-curves   --config cfg.yaml [--checkpoint posteriors/inference_round4.pkl]
python scripts/plot_results.py signal-bands  --config cfg.yaml [--posterior posteriors/posterior_round4.pkl]
python scripts/plot_results.py coverage      --config cfg.yaml [--round 4] [--n-sims 500] [--n-posterior-samples 1000]
python scripts/plot_results.py sbc-histogram --config cfg.yaml [--round 4] [--n-sims 500] [--n-posterior-samples 1000] [--n-bins 20] [--band-level 0.99]
# coverage/sbc-histogram defaults come from the config's plotting.calibration block; the flags override them
```

`corner` overlays the SBI and MCMC posteriors (`--compare-mcmc`), optionally
re-expressed in another parametrization of the signal (`--param-space`, see
"Peak parametrization"); `compare` overlays the final-round posteriors of
several runs (plus, optionally, their Nautilus samples) in one common
parameter space -- e.g. a cosmo run and a peak run fit to the same `x_o`;
`corner-rounds` instead overlays the SBI posteriors from multiple rounds of
the *same* run (default: every round), one color per round and no MCMC --
useful for visualizing how the posterior contracts round-over-round;
`loss-curves` plots per-round training/validation losses straight out of a
pickled `inference_round*.pkl` checkpoint's `.summary` (no TensorBoard
parsing needed); `signal-bands` is the reconstructed signal/foreground/noise
figure (median/mean + credible-interval bands for `Omega_GW`, each varied
foreground, and `Omega_noise`, with the fiducial curves and the PLS curve
overlaid; a fixed foreground is drawn as a single line) -- without
`--posterior` it plots only the fiducial (injected) spectra, as a pre-run
check; `coverage` runs a
simulation-based-calibration test (`sbi.analysis.run_sbc`) against `--n-sims`
fresh `(theta, x)` pairs drawn from `--round`'s own training proposal (the
prior for round 0; `posterior_{round-1}.set_default_x(x_o)` for any later
round) and plots one z-z/coverage panel per parameter, with a Jeffreys
credible band. `sbc-histogram` runs the same calibration test but plots the
rank histograms themselves (Talts et al. 2018), one panel per parameter,
against the flat expectation and its binomial band: a slope or one-sided
excess reveals a biased posterior, a U (inverted-U) shape an over-
(under-)confident one.
`--posterior`/`--compare-mcmc`/`--checkpoint` paths resolve relative to
`outputs/<run_name>/`.

## Notebook

[`notebooks/Plot_signal_slider.ipynb`](notebooks/Plot_signal_slider.ipynb) --
interactive sliders (via `ipywidgets.interact`) for the bubble-envelope
`Omega_GW` spectrum and the foreground spectra (overlaid on the PLS curve)
and for the simulated `log10(Data_AA)`/`log10(Data_TT)` data vectors; set
`FOREGROUNDS` in its setup cell to choose which foregrounds are included. The data-vector widget calls
`Simulator` directly, so it can never numerically diverge from what
`run_sequential_sbi.py` actually trains on. Requires a Jupyter kernel with
`sbi1opht` + `ipywidgets` installed (`pip install -e ".[notebook]"`), e.g.:

```bash
python -m ipykernel install --user --name sbi1opht --display-name "Python (sbi1opht)"
```

## HTCondor jobs

`jobs/htcondor/` has one submit file per script, all running through
`jobs/htcondor/run.sh` with the repo's `.venv`. Build that venv once on the
login node (Python >= 3.11; the `cu121` torch build supports the V100, A100
and H100 GPUs). `sbi==0.22.0` matches the version existing
`posteriors/*.pkl` checkpoints were pickled with -- newer `sbi` releases
moved the classes those pickles reference, so `--resume-from-round` and
`plot_results.py` would fail to load them:

```bash
/usr/bin/python3.12 -m venv .venv
.venv/bin/pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu121
.venv/bin/pip install "sbi==0.22.0" "numpy<2"
.venv/bin/pip install -e .
```

Submit from the repo root, passing the config and any extra script
arguments as submit variables (both optional; logs go to `condor-logs/`):

```bash
condor_submit jobs/htcondor/sequential_sbi.sub config=config/my_run.yaml args="--resume-from-round 3"
condor_submit jobs/htcondor/generate_simulations.sub config=config/my_run.yaml args="--n-simulations 20000 --label eval_set"
condor_submit jobs/htcondor/mcmc.sub config=config/my_run.yaml args="--n-live 3000"
```

To start the MCMC cross-check as soon as a sequential-SBI run has written its
mock observation, run `jobs/htcondor/watch_and_submit_mcmc.sh` in the
background on the submit node (worker nodes cannot submit jobs):

```bash
nohup jobs/htcondor/watch_and_submit_mcmc.sh config/my_run.yaml "--n-live 3000" \
    > condor-logs/watch_and_submit_mcmc.$(date +%s).out 2>&1 &
```

## SLURM jobs

`jobs/slurm/` has one template per script (GPU partition for the two
`Simulator`-driven, GPU-batched workflows; CPU-only `rome` for the
`nautilus`-based MCMC cross-check). Each documents its own usage/argument
forwarding at the top -- e.g.:

```bash
sbatch jobs/slurm/sequential_sbi.sh config/my_run.yaml --resume-from-round 3
sbatch jobs/slurm/generate_simulations.sh config/my_run.yaml -- --n-simulations 20000 --label eval_set
sbatch jobs/slurm/mcmc.sh config/my_run.yaml --n-live 3000
```

Adjust `--partition`/`--time`/`--cpus-per-task`/`--account` for your
allocation as needed -- these are generic starting points, not tuned to any
specific account.
