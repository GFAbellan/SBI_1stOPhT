"""Sequential NPE: `OnlineNormalizer` + the multi-round SNPE_C loop.

Why sequential: the bubble-collision posteriors are extremely narrow relative
to the prior -- non-sequential NPE wastes most of its simulation budget in
regions far from the truth. Sequential NPE (`sbi.inference.SNPE`, algorithm
SNPE_C/APT) fixes this by training a posterior each round and using
`posterior.set_default_x(x_o)` as the *next* round's proposal -- concentrating
simulation budget where the posterior mass for the actual observation lives.
`SNPE_C` corrects for the resulting proposal/prior mismatch via its atomic
loss, so the final posterior remains a faithful p(theta | x_o) despite later
rounds' theta no longer being prior-distributed.

Every round is trained by default with `fast_training.train_npe`
(`training.trainer: "fast"`): the same network and losses as sbi's
`SNPE.train` (maximum likelihood in round 0, SNPE_C's atomic loss later),
~25x faster, with learning-rate decay. An "mdn" density estimator in rounds
> 0 (sbi's non-atomic loss) always trains with sbi's own loop.
"""
from __future__ import annotations

import json
import os
import pickle
import shutil
from pathlib import Path
from typing import Optional

import torch
import torch.nn as nn
from sbi.inference import SNPE
from sbi.utils.get_nn_models import posterior_nn
from torch.utils.tensorboard import SummaryWriter

from . import io_utils, paths


class OnlineNormalizer(nn.Module):
    """Running mean/variance normalizer; used as the density estimator's embedding net.

    Near-verbatim port of train.py:18-41. The original author's comment notes
    this "improves results (reduces overfitting, better posteriors)" relative
    to the linear-layer/CNN embeddings also tried (see `build_embedding_net`'s
    other options, kept for reference). Welford's online algorithm: while
    `.training`, accumulates a running `_mean`/`_M2` (sum of squared
    deviations) over every batch it sees, then z-scores `x` with them --
    frozen at whatever they reached once `.eval()`'d for inference.
    """

    def __init__(self, shape: tuple[int, ...], epsilon: float = 1e-10, use_average_std: bool = False):
        super().__init__()
        self.register_buffer("n", torch.tensor(0, dtype=torch.long))
        self.register_buffer("_mean", torch.zeros(shape))
        self.register_buffer("_M2", torch.zeros(shape))
        self.register_buffer("epsilon", torch.tensor(epsilon))
        self.use_average_std = use_average_std
        self.dummy = nn.Parameter(torch.zeros(1))  # ensures the module has learnable parameters

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.training:
            batch_mean = x.mean(dim=0)
            batch_var = x.var(dim=0, unbiased=False)
            delta = batch_mean - self._mean

            total_n = self.n + x.shape[0]
            self._mean.copy_(self._mean + delta * x.shape[0] / total_n)
            self._M2.copy_(self._M2 + batch_var * x.shape[0] + delta.pow(2) * self.n * x.shape[0] / total_n)
            self.n += x.shape[0]

        std = torch.sqrt(self._M2 / (self.n - 1 + 1e-8) + self.epsilon)
        std = std.mean() if self.use_average_std else std
        return (x - self._mean) / std


def build_embedding_net(config, data_dim: int) -> nn.Module:
    """Embedding-net factory driven by `config.training.embedding_net.type`.

    `"online_normalizer"` (default) is what the active pipeline settled on --
    see `OnlineNormalizer`'s docstring. `"linear"`/`"mlp"`/`"identity"` are
    kept as documented, config-selectable alternatives mirroring the other
    options `train.py` tried and commented out (`nn.Linear(7940, 64)`,
    `nn.Sequential(nn.Linear(7940, 128), nn.ReLU(), nn.Linear(128, 64))`, a
    CNN embedding, ...) before settling on the normalizer -- a literal port
    would have silently dropped that exploration record. `"linear"`/`"mlp"`
    prepend the same `OnlineNormalizer` z-scoring (its benefits -- see its
    docstring -- aren't specific to the otherwise-identity "online_normalizer"
    option), then apply the linear layer / MLP on top of the normalized input.
    """
    spec = config.training.embedding_net
    kind = spec.type
    if kind == "online_normalizer":
        return nn.Sequential(OnlineNormalizer(shape=(data_dim,), use_average_std=spec.use_average_std))
    if kind == "linear":
        return nn.Sequential(
            OnlineNormalizer(shape=(data_dim,), use_average_std=spec.use_average_std),
            nn.Linear(data_dim, spec.output_dim),
        )
    if kind == "mlp":
        return nn.Sequential(
            OnlineNormalizer(shape=(data_dim,), use_average_std=spec.use_average_std),
            nn.Linear(data_dim, 128), nn.ReLU(), nn.Linear(128, spec.output_dim),
        )
    if kind == "identity":
        return nn.Identity()
    raise ValueError(
        f"Unknown training.embedding_net.type {kind!r}; "
        "expected one of 'online_normalizer', 'linear', 'mlp', 'identity'"
    )


def _fixup_reloaded_summary_writer(inference: SNPE, run_dir: Optional[Path] = None) -> None:
    """Undo the stray `SummaryWriter` that `SNPE.__setstate__` creates on every unpickle.

    `NeuralInference.__getstate__` nulls out `_summary_writer` before pickling
    (it isn't picklable), and `__setstate__` unconditionally replaces it with a
    fresh `self._default_summary_writer()` -- anchored at
    `sbi.utils.io.get_log_root() == os.getcwd()/sbi-logs/SNPE_C/<timestamp>/`,
    *irrespective* of where the checkpoint's run lives. Every `pickle.load` of an
    `inference_round*.pkl` (`--resume-from-round`, `load_inference_checkpoint`)
    therefore creates -- as a side effect, before any `.train()` call -- exactly
    the kind of stray top-level `./sbi-logs/` directory the round-0 `SNPE(...)`
    constructor's explicit `summary_writer=` argument (above) was added to avoid.

    Closes that writer -- `SummaryWriter.__init__` eagerly creates both the
    leaf directory *and* an `events.out.tfevents...` file inside it, so a plain
    `os.removedirs` would find it non-empty and silently no-op (caught below).
    Instead: `shutil.rmtree` the leaf (the file is ours, just created, safe to
    remove), then `os.removedirs` its now-possibly-empty parents (`SNPE_C/`,
    `sbi-logs/`) -- which walks up deleting only as long as each level is empty,
    so it cannot touch unrelated content (e.g. another round's stray sibling, or
    a real `./sbi-logs/` the user happens to have for some other reason). If
    `run_dir` is given (the `--resume-from-round` path, where `.train()` runs
    again), replaces it with one properly anchored under `run_dir/sbi-logs`,
    mirroring the round-0 constructor; otherwise (the `load_inference_checkpoint`
    read-only path -- `inference.summary` is plain pickled data, never written
    through the writer) leaves it `None`, since that loaded object is never trained.
    """
    stray_writer = inference._summary_writer
    stray_log_dir = Path(stray_writer.log_dir)
    stray_writer.close()
    shutil.rmtree(stray_log_dir, ignore_errors=True)
    try:
        os.removedirs(stray_log_dir.parent)
    except OSError:
        pass  # parent not empty (sibling stray dir, or pre-existing content) -- leave it, untouched
    inference._summary_writer = (
        SummaryWriter(log_dir=str(run_dir / "sbi-logs")) if run_dir is not None else None
    )


def _sample_with_finite_prior(proposal, prior, n: int, **sample_kwargs) -> torch.Tensor:
    """`proposal.sample((n,))`, redrawing any row where `prior.log_prob` is not finite.

    torch's `Uniform` is inconsistent at its upper edge: its `support` is the
    closed interval `[low, high]` (so sbi's posterior sampler, which rejects
    samples outside the prior's support, keeps a draw at exactly `high`), but
    `log_prob` uses `[low, high)` and returns -inf there -- which aborts the
    SNPE_C atomic loss ("NaN/Inf present in prior eval"). A posterior pressing
    against a uniform prior edge (e.g. `log10_kappaAlphaBlob` at 0) can hit
    exactly `high` in float32: observed once in 600k draws. Such points carry
    zero prior density, so dropping and redrawing them changes nothing else.
    """
    theta = proposal.sample((n,), **sample_kwargs)
    while True:
        finite = torch.isfinite(prior.log_prob(theta))
        if finite.all():
            return theta
        n_bad = int((~finite).sum())
        print(f"redrawing {n_bad} proposal sample(s) with zero prior density (on a uniform prior's upper edge)")
        theta = torch.cat([theta[finite], proposal.sample((n_bad,), **sample_kwargs)])


def run_sequential_snpe(
    config, simulator, prior, x_o: torch.Tensor, run_dir: Path,
    *, start_round: int = 0, inference: Optional[SNPE] = None, posterior=None,
):
    """Run rounds `start_round..config.training.num_rounds - 1` of sequential SNPE_C (APT); return the final posterior.

    Round 0 draws `theta` from `prior`; every later round `k` draws from
    `posterior.set_default_x(x_o)` -- the posterior trained on rounds `0..k-1`,
    focused on the actual observation -- so simulation budget concentrates
    where the posterior mass for *this* `x_o` actually lives (with a prior
    much wider than the true posterior, non-sequential NPE would waste most
    of its budget on irrelevant regions). `proposal=None` is
    passed to `append_simulations` for round 0 (theta sampled from the prior;
    `SNPE_C` trains it with the plain MLE loss) and `proposal=proposal` for
    later rounds (theta sampled off-prior; `SNPE_C`'s atomic loss corrects for
    the mismatch -- this is what keeps the final posterior a faithful
    p(theta | x_o) despite later rounds' theta no longer being
    prior-distributed).

    Writes, per round `k`: the simulated batch
    (`run_dir/simulations/round_k/batch_*.h5` + manifest) and two
    checkpoints, `posteriors/{posterior,inference}_round{k}.pkl`. The
    `inference` checkpoint is what makes resuming possible (it already holds
    every prior round's simulations/proposals -- reload it and continue from
    round `k`, e.g. after a cluster job's wall-time limit interrupts a long
    sequential run); it also carries `inference.summary` (per-epoch
    training/validation log-probs accumulated over every round trained so
    far) for `plotting.plot_loss_curves` -- see
    `load_inference_checkpoint`.

    `config.training.num_simulations_per_round` is assumed already resolved by
    `config.py` to a `list[int]` of length `num_rounds` (scalar configs are
    repeated there, not here).

    Resuming (`scripts/run_sequential_sbi.py --resume-from-round k`): pass
    `start_round=k` together with the unpickled `inference_round{k-1}.pkl` /
    `posterior_round{k-1}.pkl` checkpoints as `inference`/`posterior`. The
    `inference` object already holds every earlier round's
    simulations/proposals/training history, so picking the loop back up at
    `k` (rather than rebuilding from scratch) continues the *same* sequential
    run -- the scenario the per-round checkpoints exist for.
    """
    num_rounds = config.training.num_rounds
    num_simulations = config.training.num_simulations_per_round
    de_spec = config.training.density_estimator
    param_names = simulator.model.param_names

    sim_dir = run_dir / "simulations"
    posterior_dir = run_dir / "posteriors"
    posterior_dir.mkdir(parents=True, exist_ok=True)

    if start_round == 0:
        embedding_net = build_embedding_net(config, simulator.data_length)
        density_estimator_build_fun = posterior_nn(
            model=de_spec.model_type,
            embedding_net=embedding_net,
            hidden_features=de_spec.hidden_features,
            num_transforms=de_spec.num_transforms,
        )
        inference = SNPE(
            prior=prior,
            density_estimator=density_estimator_build_fun,
            device=str(simulator.device),
            show_progress_bars=True,
            # default `summary_writer=None` would create `./sbi-logs/` relative to the cwd
            # (polluting the package directory); anchor it under this run's own output tree.
            summary_writer=SummaryWriter(log_dir=str(run_dir / "sbi-logs")),
        )
        posterior = None
    elif inference is None or posterior is None:
        raise ValueError(
            "resuming requires both `inference` and `posterior` from round "
            f"{start_round - 1} (load posteriors/{{inference,posterior}}_round{start_round - 1}.pkl "
            "via `load_inference_checkpoint`/`pickle.load` and pass them in)"
        )
    else:
        # unpickling `inference` just created a stray default-anchored SummaryWriter
        # (see `_fixup_reloaded_summary_writer`); replace it with one anchored here
        # before `.train()` runs again below.
        _fixup_reloaded_summary_writer(inference, run_dir)

    for k in range(start_round, num_rounds):
        theta_reused = x_reused = None
        if k == 0:
            proposal = prior
            theta_reused, x_reused = _load_round0_simulations(config, simulator, num_simulations[0])
            n_reused = 0 if theta_reused is None else theta_reused.shape[0]
            theta = proposal.sample((num_simulations[k] - n_reused,))
        else:
            proposal = posterior.set_default_x(x_o)
            theta = _sample_with_finite_prior(
                proposal, prior, num_simulations[k], show_progress_bars=True
            )
        print(
            f"--- sequential SNPE round {k}/{num_rounds - 1}: "
            f"simulating {theta.shape[0]} draws from "
            f"{'the prior' if k == 0 else 'the x_o-focused proposal'} ---"
        )

        # Kept in system memory: only the trainer's own copy goes to the GPU (2M
        # simulations are 16 GB of x, so one more GPU copy would not fit 40 GB).
        x = (simulator(theta) if theta.shape[0] > 0 else theta.new_empty((0, simulator.data_length))).cpu()
        theta = theta.cpu()
        bank_complete = theta_reused is not None and theta.shape[0] == 0 and (
            config.training.round0_simulations_from == config.run_name
        )

        if theta_reused is not None:
            # Stored prior draws are as valid round-0 training data as fresh ones.
            theta, x = torch.cat([theta_reused, theta]), torch.cat([x_reused, x])
            print(f"--- round 0 trains on {theta.shape[0]} simulations ({theta_reused.shape[0]} reused) ---")
            theta_reused = x_reused = None   # free the pieces

        # The stored round_k bank is exactly what round k trains on (reused + new
        # draws). Written next to it and swapped in only when complete, so a bank
        # that is being extended in place survives a crash mid-write.
        round_dir = sim_dir / f"round_{k}"
        staging_dir = sim_dir / f"round_{k}.writing"
        if bank_complete:
            # This run's own stored bank already holds every draw (e.g. retraining
            # after a crash): nothing new to store.
            pass
        else:
            io_utils.write_batches(
                staging_dir,
                x,
                theta,
                batch_size=config.storage.batch_size,
                param_names=param_names,
                config_hash=config.simulation_hash,
                compression=config.storage.compression,
                show_progress=True,
            )
            if round_dir.exists():
                shutil.rmtree(round_dir)
            staging_dir.rename(round_dir)
        # sbi's own copy of the simulations stays in system memory: the fast trainer
        # moves what it trains on to the GPU itself, and sbi's loop moves one batch
        # at a time (its several GPU copies would not fit ~1M simulations on a 40 GB GPU).
        inference = inference.append_simulations(
            theta, x, proposal=(None if k == 0 else proposal), data_device="cpu",
        )
        if config.training.trainer == "fast" and (k == 0 or de_spec.model_type != "mdn"):
            _train_round_fast(config, inference, k, *((theta, x) if k == 0 else inference.get_simulations()[:2]))
        else:
            inference.train(
                training_batch_size=config.training.training_batch_size,
                learning_rate=config.training.learning_rate,
                validation_fraction=config.training.validation_fraction,
                max_num_epochs=config.training.max_num_epochs,
                stop_after_epochs=config.training.stop_after_epochs,
                discard_prior_samples=False,
                show_train_summary=True,
            )
        posterior = inference.build_posterior()

        with open(posterior_dir / f"posterior_round{k}.pkl", "wb") as fh:
            pickle.dump(posterior, fh)
        with open(posterior_dir / f"inference_round{k}.pkl", "wb") as fh:
            pickle.dump(inference, fh)
        # Loss history on its own (a few kB): enough for `plot_results.py loss-curves`, so the
        # ~16 GB inference pickle of a 2M-simulation run can be deleted once no more rounds follow.
        save_training_summary(inference.summary, posterior_dir / f"training_summary_round{k}.json")

        # `inference_round{k}.pkl` carries every (theta, x) pair simulated so
        # far (sbi's atomic-loss correction needs the full history), growing by
        # one round's worth of x-vectors every round. --resume-from-round only
        # ever needs the immediately-preceding round's checkpoint, and
        # inference.summary (for loss curves) is cumulative, so the previous
        # round's copy is now redundant.
        if k > 0:
            (posterior_dir / f"inference_round{k - 1}.pkl").unlink(missing_ok=True)
            (posterior_dir / f"training_summary_round{k - 1}.json").unlink(missing_ok=True)

    return posterior


def save_training_summary(summary: dict, path) -> None:
    """Write sbi's `inference.summary` (per-epoch losses, cumulative over rounds) to `path` as JSON."""
    def plain(value):
        if isinstance(value, (list, tuple)):
            return [plain(v) for v in value]
        return value.item() if hasattr(value, "item") else value
    with open(path, "w") as fh:
        json.dump({key: plain(value) for key, value in summary.items()}, fh)


def load_training_summary(path) -> dict:
    """Read a `training_summary_round*.json` written by `save_training_summary`."""
    with open(path) as fh:
        return json.load(fh)


def _train_round_fast(config, inference: SNPE, k: int, theta: torch.Tensor, x: torch.Tensor) -> None:
    """Train round `k` with `fast_training.train_npe`, leaving `inference` as `inference.train()` would.

    `theta`, `x`: every simulation so far (all rounds). As sbi does: a fresh
    random train/validation split each round; in round 0 a new network
    (z-scored on the training rows) trained by maximum likelihood, in later
    rounds the same network trained further with SNPE_C's atomic loss.
    Afterwards `inference` holds the trained network (so `build_posterior()`
    and later rounds pick it up) and the per-epoch history in
    `inference.summary` (loss curves).
    """
    from .fast_training import build_density_estimator, train_npe   # fast_training imports this module

    tc = config.training
    device = torch.device(inference._device)
    n = theta.shape[0]
    permuted = torch.randperm(n)   # as sbi's get_dataloaders
    n_train = int((1 - tc.validation_fraction) * n)
    if k == 0:
        # z-scoring statistics from the training rows, gathered in system memory
        # (a GPU copy of them would not fit next to the data for 2M simulations)
        rows = permuted[:n_train]
        net, loss, log_prior = build_density_estimator(config, theta.cpu()[rows], x.cpu()[rows]).to(device), "mle", None
        del rows
    theta, x = theta.to(device), x.to(device)
    train_idx, val_idx = permuted[:n_train].to(device), permuted[n_train:].to(device)
    if k > 0:
        net, loss = inference._neural_net.to(device), "atomic"
        with torch.no_grad():
            log_prior = torch.cat([inference._prior.log_prob(chunk) for chunk in theta.split(65536)]).to(device)
        if not torch.isfinite(log_prior).all():
            raise ValueError(f"round {k}: {int((~torch.isfinite(log_prior)).sum())} simulations have zero prior density")

    def log_epoch(h):
        print(f"epoch {h.epochs_trained:4d}  train {h.training_log_probs[-1]:8.4f}  "
              f"val {h.validation_log_probs[-1]:8.4f}  best {h.best_validation_log_prob:8.4f} "
              f"(epoch {h.best_epoch})  lr {h.learning_rates[-1]:.2e}  clipped {100 * h.clipped_fractions[-1]:.1f}%  "
              f"{h.epoch_durations_sec[-1]:.2f} s", flush=True)

    cuda_graph = device.type == "cuda"   # on a GPU, always (identical results, ~4.5x faster)
    print(f"--- round {k}: fast training ({'maximum likelihood' if k == 0 else 'atomic loss'}) "
          f"on {n_train} simulations ({n - n_train} validation), batch {tc.training_batch_size}, "
          f"lr {tc.learning_rate:g} ({tc.lr_schedule}), CUDA graph {'on' if cuda_graph else 'off'} ---", flush=True)
    history = train_npe(
        net, theta, x, train_idx, val_idx,
        batch_size=tc.training_batch_size, learning_rate=tc.learning_rate, max_num_epochs=tc.max_num_epochs,
        stop_after_epochs=tc.stop_after_epochs, min_improvement=0.005,
        lr_schedule=tc.lr_schedule, lr_decay_factor=tc.lr_decay_factor,
        lr_decay_patience=tc.lr_decay_patience, min_learning_rate=1e-5,
        on_epoch=log_epoch, cuda_graph=cuda_graph,
        loss=loss, log_prior=log_prior,   # gradient clip (5) and atoms (10): sbi's defaults
    )
    net.zero_grad(set_to_none=True)

    inference._neural_net = net
    inference._round = k
    inference.train_indices, inference.val_indices = train_idx.cpu(), val_idx.cpu()
    inference.epoch = history.epochs_trained
    inference._val_log_prob = history.validation_log_probs[-1]
    inference._best_val_log_prob = history.best_validation_log_prob
    summary = inference._summary
    summary["training_log_probs"].extend(history.training_log_probs)
    summary["validation_log_probs"].extend(history.validation_log_probs)
    summary["epoch_durations_sec"].extend(history.epoch_durations_sec)
    summary["epochs_trained"].append(history.epochs_trained)
    summary["best_validation_log_prob"].append(history.best_validation_log_prob)
    inference._summarize(round_=k)   # TensorBoard, as sbi does
    print(f"--- round {k}: best validation log-prob {history.best_validation_log_prob:.4f} at epoch "
          f"{history.best_epoch} of {history.epochs_trained} ({sum(history.epoch_durations_sec) / 60:.1f} min) ---",
          flush=True)


def _load_round0_simulations(config, simulator, n_total: int):
    """`(theta, x)` of run `config.training.round0_simulations_from`'s round-0 bank, or `(None, None)`.

    The source may be the active run itself: its stored bank is then extended
    in place (e.g. 500k -> 1M prior draws, simulating only the new 500k).

    Checked against the active config first (`io_utils.check_manifest_compatible`:
    same simulation hash -- template, parametrization, priors, grid,
    foregrounds, noise model -- same parameters and data length), so only draws from the
    very same prior and simulator are ever mixed in.
    """
    source = config.training.round0_simulations_from
    if source is None:
        return None, None
    directory = paths.OUTPUTS_DIR / source / "simulations" / "round_0"
    io_utils.check_manifest_compatible(
        io_utils.read_manifest(directory), config_hash=config.simulation_hash,
        param_names=simulator.model.param_names, data_length=simulator.data_length,
    )
    x, theta = io_utils.load_all_batches(directory)
    if theta.shape[0] > n_total:
        raise ValueError(
            f"{directory} holds {theta.shape[0]} simulations, more than num_simulations_per_round[0] = {n_total}"
        )
    print(f"--- reusing {theta.shape[0]} round-0 simulations from {directory} ---")
    as_tensor = lambda a: torch.as_tensor(a, dtype=torch.float32)   # system memory, as the new draws (see run_sequential_snpe)
    return as_tensor(theta), as_tensor(x)


def load_inference_checkpoint(path: Path) -> SNPE:
    """Load a pickled `inference_round{k}.pkl` -- for resuming or for `inference.summary` (loss curves).

    Immediately discards the stray default-anchored `SummaryWriter` `pickle.load`
    creates as a side effect of unpickling (see `_fixup_reloaded_summary_writer`):
    `plot_results.py loss-curves` only reads `inference.summary` (plain pickled
    data) and never trains this object, so no replacement writer is needed.
    """
    with open(path, "rb") as fh:
        inference = pickle.load(fh)
    _fixup_reloaded_summary_writer(inference)
    return inference
