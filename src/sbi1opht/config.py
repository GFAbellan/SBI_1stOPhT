"""YAML config loading -> validated, immutable `Config`.

One YAML file (`config/default_config.yaml`, or any user copy of it) drives
every script: fiducial parameters, priors, frequency-grid choice, simulator/
storage/training/progress/plotting settings. `load_config(path)` parses it
into a tree of small `@dataclass` containers mirroring the YAML structure
1:1 -- every script and module reads the *same* validated `Config`, so e.g.
`run_sequential_sbi.py` and `run_mcmc.py` can never silently disagree about
the fiducials or the frequency grid.

Validation performed here (fail fast at load time, not mid-run):
- `template.name` (+ optional `template.parametrization`, default
  `"cosmo"`) must be a registered `SignalTemplate` (see `templates`),
  and every entry of `foregrounds` a registered `ForegroundTemplate` (see
  `foregrounds`), listed at most once.
- `priors` and `fiducials` must each have an entry for every parameter of
  the active model -- `model.SpectralModel.param_names`: the template's
  signal parameters, each active foreground's parameters, then `P`, `A`
  (the authoritative `theta` column order used everywhere downstream; the
  order of the YAML keys themselves doesn't matter). Entries for a
  registered foreground that is *not* active are allowed and ignored, so a
  config can keep fiducials/priors for all foregrounds and switch them on
  or off by editing only the `foregrounds:` list. Entries for the signal's
  *other* parametrization are allowed too: its priors set the target prior
  of derived constraints (`derived`), and its fiducials, where they follow
  deterministically from the active ones (e.g. peak from cosmo), are filled
  in here -- and must agree if also given. Any other key is an error (most
  likely a typo).
- `training.num_simulations_per_round` is resolved here to a `list[int]` of
  length `training.num_rounds` (a scalar is repeated; a list is length-
  checked) -- `sequential_npe.run_sequential_snpe` assumes this is already
  done (see its docstring).

Also computes `Config.simulation_hash` -- an opaque fingerprint of every
config section that determines what `simulator(theta)` produces (template,
priors, frequency grid, foregrounds, simulator noise model), used by `io_utils.check_manifest_compatible`
to guard against silently reusing simulation batches drawn under a different
physics setup. Only the *active* parameters' priors enter it, so keeping
fiducials/priors for inactive foregrounds in a config doesn't change it.
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import yaml

from .derived import derived_fiducials
from .foregrounds import FOREGROUND_REGISTRY, get_foregrounds
from .model import SpectralModel
from .templates import DEFAULT_PARAMETRIZATION, alternate_param_names, get_template


@dataclass(frozen=True)
class TemplateConfig:
    name: str
    parametrization: str = DEFAULT_PARAMETRIZATION


@dataclass(frozen=True)
class FrequencyGridConfig:
    mode: str
    precomputed_file: Optional[str] = None


@dataclass(frozen=True)
class MockObservationConfig:
    seed: int
    # Copy x_o from this other run instead of simulating it (same data across
    # runs in different parametrizations); see `simulator.generate_or_load_mock_observation`.
    reuse_from_run: Optional[str] = None


@dataclass(frozen=True)
class SimulatorConfig:
    device: str
    simulation_batch_size: int
    # "separate" (arXiv:2309.08430) | "combined", see the `simulator` module docstring. Configs
    # without the key (every run before it existed) get "separate", i.e. their own simulator.
    noise_model: str = "separate"


@dataclass(frozen=True)
class StorageConfig:
    batch_size: int
    compression: str


@dataclass(frozen=True)
class DensityEstimatorConfig:
    model_type: str
    hidden_features: int
    num_transforms: int


@dataclass(frozen=True)
class EmbeddingNetConfig:
    type: str
    use_average_std: bool = False
    output_dim: int = 64


@dataclass(frozen=True)
class TrainingConfig:
    num_rounds: int
    num_simulations_per_round: list[int]
    learning_rate: float
    validation_fraction: float
    max_num_epochs: int
    training_batch_size: int
    density_estimator: DensityEstimatorConfig
    embedding_net: EmbeddingNetConfig
    # Run whose stored round-0 (prior) simulations seed this run's round 0, so
    # only the remaining num_simulations_per_round[0] draws are simulated anew
    # (see sequential_npe.run_sequential_snpe); may be this run itself, to
    # extend its own bank in place.
    round0_simulations_from: Optional[str] = None
    # Trainer: "fast" = sbi1opht.fast_training.train_npe (same losses and
    # network as sbi, ~25x faster, learning-rate decay); "sbi" = sbi's own
    # SNPE.train. An "mdn" estimator in rounds > 0 always uses sbi's.
    trainer: str = "fast"
    # Shared by both trainers: stop after this many epochs without a validation
    # gain (of at least 0.005 for "fast").
    stop_after_epochs: int = 20
    # "fast" trainer only (see fast_training.train_npe; learning-rate floor 1e-5).
    lr_schedule: str = "plateau"
    lr_decay_factor: float = 0.5
    lr_decay_patience: int = 10

    def __post_init__(self):
        if self.trainer not in ("fast", "sbi"):
            raise ValueError(f"training.trainer must be 'fast' or 'sbi', not {self.trainer!r}")
        if self.lr_schedule not in ("constant", "plateau", "cosine"):
            raise ValueError(f"training.lr_schedule must be 'constant', 'plateau' or 'cosine', not {self.lr_schedule!r}")


@dataclass(frozen=True)
class ReconstructedSignalConfig:
    n_theta_draws: int
    central_statistic: str
    credible_intervals: list[float]


@dataclass(frozen=True)
class CalibrationConfig:
    """`plot_results.py coverage` / `sbc-histogram` settings (each overridable on the command line)."""
    n_sims: int = 500
    n_posterior_samples: int = 1000
    n_bins: int = 20
    band_level: float = 0.99


@dataclass(frozen=True)
class PlottingConfig:
    pls_file: str
    corner_backend: str
    n_posterior_samples: int
    reconstructed_signal: ReconstructedSignalConfig
    calibration: CalibrationConfig = CalibrationConfig()


@dataclass(frozen=True)
class Config:
    run_name: str
    template: TemplateConfig
    foregrounds: list
    frequency_grid: FrequencyGridConfig
    fiducials: dict
    mock_observation: MockObservationConfig
    priors: dict
    simulator: SimulatorConfig
    storage: StorageConfig
    training: TrainingConfig
    plotting: PlottingConfig
    simulation_hash: str
    source_path: Optional[Path] = None


def load_config(path) -> Config:
    """Load and validate a `Config` from a YAML file at `path`."""
    path = Path(path)
    with open(path) as fh:
        raw = yaml.safe_load(fh)
    return _build_config(raw, source_path=path)


def _build_config(raw: dict, *, source_path: Optional[Path] = None) -> Config:
    template_name = raw["template"]["name"]
    parametrization = raw["template"].get("parametrization", DEFAULT_PARAMETRIZATION)
    try:
        template = get_template(template_name, parametrization)
    except KeyError as err:
        raise ValueError(err.args[0]) from None

    foregrounds = [str(name) for name in (raw.get("foregrounds") or [])]
    unknown = [name for name in foregrounds if name not in FOREGROUND_REGISTRY]
    if unknown:
        raise ValueError(f"Unknown foreground(s) {unknown}; available: {', '.join(sorted(FOREGROUND_REGISTRY))}")
    if len(set(foregrounds)) != len(foregrounds):
        raise ValueError(f"config.foregrounds lists a foreground more than once: {foregrounds}")
    model = SpectralModel(template, get_foregrounds(foregrounds))

    active_names = model.param_names
    allowed_extra_names = {
        name
        for fg_name, fg_cls in FOREGROUND_REGISTRY.items()
        if fg_name not in foregrounds
        for name in fg_cls.param_names
    } | set(alternate_param_names(template_name, parametrization))

    fiducials = {name: float(value) for name, value in raw["fiducials"].items()}
    for name, value in derived_fiducials(template_name, fiducials).items():
        if name in fiducials and not math.isclose(fiducials[name], value, rel_tol=1e-9, abs_tol=1e-9):
            raise ValueError(
                f"config.fiducials[{name!r}] = {fiducials[name]} disagrees with {value}, "
                "derived from the fiducials of the other parametrization"
            )
        fiducials[name] = value
    _check_param_keys("priors", raw["priors"], active_names, allowed_extra_names)
    _check_param_keys("fiducials", fiducials, active_names, allowed_extra_names)

    training_raw = raw["training"]
    num_rounds = int(training_raw["num_rounds"])
    num_simulations_per_round = _resolve_num_simulations_per_round(
        training_raw["num_simulations_per_round"], num_rounds
    )

    simulation_hash = _compute_simulation_hash(
        template_name=template_name,
        parametrization=parametrization,
        priors={name: raw["priors"][name] for name in active_names},
        frequency_grid=raw["frequency_grid"],
        foregrounds=foregrounds,
        noise_model=raw["simulator"].get("noise_model", "separate"),
    )

    return Config(
        run_name=str(raw["run_name"]),
        template=TemplateConfig(name=template_name, parametrization=parametrization),
        foregrounds=foregrounds,
        frequency_grid=FrequencyGridConfig(**raw["frequency_grid"]),
        fiducials=fiducials,
        mock_observation=MockObservationConfig(
            seed=int(raw["mock_observation"]["seed"]),
            reuse_from_run=raw["mock_observation"].get("reuse_from_run"),
        ),
        priors=dict(raw["priors"]),
        simulator=SimulatorConfig(**raw["simulator"]),
        storage=StorageConfig(**raw["storage"]),
        training=TrainingConfig(
            num_rounds=num_rounds,
            num_simulations_per_round=num_simulations_per_round,
            learning_rate=float(training_raw["learning_rate"]),
            validation_fraction=float(training_raw["validation_fraction"]),
            max_num_epochs=int(training_raw["max_num_epochs"]),
            training_batch_size=int(training_raw["training_batch_size"]),
            density_estimator=DensityEstimatorConfig(**training_raw["density_estimator"]),
            embedding_net=EmbeddingNetConfig(**training_raw["embedding_net"]),
            round0_simulations_from=training_raw.get("round0_simulations_from"),
            **{key: type_(training_raw[key]) for key, type_ in _OPTIONAL_TRAINING_KEYS.items() if key in training_raw},
        ),
        plotting=PlottingConfig(
            pls_file=raw["plotting"]["pls_file"],
            corner_backend=raw["plotting"]["corner_backend"],
            n_posterior_samples=int(raw["plotting"]["n_posterior_samples"]),
            reconstructed_signal=ReconstructedSignalConfig(**raw["plotting"]["reconstructed_signal"]),
            calibration=CalibrationConfig(**raw["plotting"].get("calibration", {})),
        ),
        simulation_hash=simulation_hash,
        source_path=source_path,
    )


_OPTIONAL_TRAINING_KEYS = {
    "trainer": str, "stop_after_epochs": int,
    "lr_schedule": str, "lr_decay_factor": float, "lr_decay_patience": int,
}


def _check_param_keys(section: str, entries: dict, active_names: list[str], allowed_extra_names: set[str]) -> None:
    """Every active parameter must have an entry; extras are allowed only for inactive foregrounds / the other parametrization."""
    missing = [name for name in active_names if name not in entries]
    unexpected = [name for name in entries if name not in active_names and name not in allowed_extra_names]
    if missing or unexpected:
        raise ValueError(
            f"config.{section} must have an entry for each of {active_names} "
            "(template signal parameters, active foregrounds' parameters, then ['P', 'A']); "
            f"missing {missing}, unexpected {unexpected} (entries for registered-but-inactive "
            f"foregrounds and the signal's other parametrization are allowed: {sorted(allowed_extra_names)})"
        )


def _resolve_num_simulations_per_round(spec, num_rounds: int) -> list[int]:
    """Scalar `spec` -> repeated `num_rounds` times; list `spec` -> length-checked.

    Lives here (not in `sequential_npe.run_sequential_snpe`) so the
    repeat-vs-validate decision is made once, at load time -- a malformed
    per-round schedule fails immediately with a clear message rather than
    partway through a long sequential run.
    """
    if isinstance(spec, (list, tuple)):
        if len(spec) != num_rounds:
            raise ValueError(
                f"training.num_simulations_per_round has {len(spec)} entries "
                f"but training.num_rounds = {num_rounds}; provide either a single "
                "number (repeated every round) or a list with exactly num_rounds entries"
            )
        return [int(n) for n in spec]
    return [int(spec)] * num_rounds


def _compute_simulation_hash(
    *, template_name: str, parametrization: str, priors: dict, frequency_grid: dict, foregrounds: list,
    noise_model: str,
) -> str:
    """Stable fingerprint of everything that determines what `simulator(theta)` produces.

    The template (signal physics), the joint prior (which parameters exist
    and their families/bounds -- not just their names: a differently-bounded
    prior samples a different region of parameter space), the frequency
    grid, and any foregrounds all change the *meaning* of a stored
    `(theta, x)` pair. Training hyperparameters, storage layout, and
    run-naming deliberately do not feed into this -- they change how a
    posterior is fit to the simulations, not what the simulations are.
    The parametrization and the simulator's noise model enter only when
    they aren't the default, so runs made before these options existed keep
    their hash.
    """
    fields = {"template": template_name, "priors": priors, "frequency_grid": frequency_grid, "foregrounds": foregrounds}
    if parametrization != DEFAULT_PARAMETRIZATION:
        fields["parametrization"] = parametrization
    if noise_model != "separate":
        fields["noise_model"] = noise_model
    payload = json.dumps(fields, sort_keys=True)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def dump_config(config: Config, path) -> None:
    """Write a YAML snapshot of `config` to `path` (the `outputs/<run_name>/config_used.yaml` reproducibility record).

    `dataclasses.asdict` recursively converts every nested dataclass to a
    plain dict whose keys match the YAML schema's by construction (each
    dataclass field is named after its YAML key) -- so `load_config` can
    read this snapshot straight back into an equivalent `Config`. The two
    derived/non-serializable fields (`simulation_hash`, recomputed from the
    other sections; `source_path`, a `Path`) are dropped.
    """
    raw = dataclasses.asdict(config)
    raw.pop("simulation_hash", None)
    raw.pop("source_path", None)
    with open(path, "w") as fh:
        yaml.safe_dump(raw, fh, sort_keys=False)
