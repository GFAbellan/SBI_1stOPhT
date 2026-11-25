"""Fast NPE training: sbi's losses and stopping rule without sbi's data loader.

sbi 0.22's `SNPE.train` builds each batch by indexing a `TensorDataset` one
sample at a time, then stacking, and calls `.item()` on every batch, which
makes the CPU wait for the GPU at every step. With 1M simulations at batch
size 256 the GPU sat idle most of the time (~35% average use, ~60 s/epoch on an
H100).

When all simulations come from the prior (round 0), sbi's loss is plain
maximum likelihood, mean of -log q(theta | x), so `train_npe` trains the very
same network with the same procedure: Adam, gradient-norm clipping at 5,
early stopping after `stop_after_epochs` epochs without a better validation
log-prob, best-epoch weights restored. It keeps theta and x on the GPU,
slices each batch out of a shuffled index, and reads the loss back once per
epoch. Optionally the learning rate is halved whenever the validation
log-prob stops improving (`lr_schedule="plateau"`).

The remaining fixed cost per step (~20-30 ms on an A100, whatever the batch
size) is Python launching ~1000 small GPU operations, made worse by CPU-GPU
syncs inside nflows: its spline layers select entries with boolean masks, and
its LU layers copy NumPy index arrays to the GPU on every pass.
`sync_free_flow_ops` replaces both with sync-free equivalents (identical
results), which also allows recording forward + backward as a CUDA graph.

Later rounds of sequential NPE (theta from a proposal) use SNPE_C's atomic
loss instead (`loss="atomic"`, see `atomic_log_prob`).
"""
from __future__ import annotations

import contextlib
import copy
import time
import weakref
from dataclasses import asdict, dataclass, field
from typing import Callable, Optional

import numpy as np
import torch
import torch.nn.functional as F
from nflows.transforms import splines as nflows_splines
from nflows.transforms.lu import LULinear
from nflows.transforms.splines import rational_quadratic as nflows_rqs
from nflows.utils import torchutils
from sbi.utils.get_nn_models import posterior_nn
from torch.nn.utils import clip_grad_norm_

from .sequential_npe import build_embedding_net


def _rqs_without_checks(inputs, unnormalized_widths, unnormalized_heights, unnormalized_derivatives,
                        inverse, left, right, bottom, top, min_bin_width, min_bin_height, min_derivative):
    """nflows' `rational_quadratic_spline` minus its input-domain check and discriminant assert (both sync)."""
    num_bins = unnormalized_widths.shape[-1]
    widths = F.softmax(unnormalized_widths, dim=-1)
    widths = min_bin_width + (1 - min_bin_width * num_bins) * widths
    cumwidths = torch.cumsum(widths, dim=-1)
    cumwidths = F.pad(cumwidths, pad=(1, 0), mode="constant", value=0.0)
    cumwidths = (right - left) * cumwidths + left
    cumwidths[..., 0] = left
    cumwidths[..., -1] = right
    widths = cumwidths[..., 1:] - cumwidths[..., :-1]

    derivatives = min_derivative + F.softplus(unnormalized_derivatives)

    heights = F.softmax(unnormalized_heights, dim=-1)
    heights = min_bin_height + (1 - min_bin_height * num_bins) * heights
    cumheights = torch.cumsum(heights, dim=-1)
    cumheights = F.pad(cumheights, pad=(1, 0), mode="constant", value=0.0)
    cumheights = (top - bottom) * cumheights + bottom
    cumheights[..., 0] = bottom
    cumheights[..., -1] = top
    heights = cumheights[..., 1:] - cumheights[..., :-1]

    locations = cumheights if inverse else cumwidths
    bin_idx = torchutils.searchsorted(locations, inputs)[..., None]

    input_cumwidths = cumwidths.gather(-1, bin_idx)[..., 0]
    input_bin_widths = widths.gather(-1, bin_idx)[..., 0]
    input_cumheights = cumheights.gather(-1, bin_idx)[..., 0]
    delta = heights / widths
    input_delta = delta.gather(-1, bin_idx)[..., 0]
    input_derivatives = derivatives.gather(-1, bin_idx)[..., 0]
    input_derivatives_plus_one = derivatives[..., 1:].gather(-1, bin_idx)[..., 0]
    input_heights = heights.gather(-1, bin_idx)[..., 0]

    if inverse:
        a = (inputs - input_cumheights) * (
            input_derivatives + input_derivatives_plus_one - 2 * input_delta
        ) + input_heights * (input_delta - input_derivatives)
        b = input_heights * input_derivatives - (inputs - input_cumheights) * (
            input_derivatives + input_derivatives_plus_one - 2 * input_delta
        )
        c = -input_delta * (inputs - input_cumheights)
        discriminant = b.pow(2) - 4 * a * c
        root = (2 * c) / (-b - torch.sqrt(discriminant))
        outputs = root * input_bin_widths + input_cumwidths
        theta_one_minus_theta = root * (1 - root)
        denominator = input_delta + (
            (input_derivatives + input_derivatives_plus_one - 2 * input_delta) * theta_one_minus_theta
        )
        derivative_numerator = input_delta.pow(2) * (
            input_derivatives_plus_one * root.pow(2)
            + 2 * input_delta * theta_one_minus_theta
            + input_derivatives * (1 - root).pow(2)
        )
        return outputs, -(torch.log(derivative_numerator) - 2 * torch.log(denominator))

    theta = (inputs - input_cumwidths) / input_bin_widths
    theta_one_minus_theta = theta * (1 - theta)
    numerator = input_heights * (input_delta * theta.pow(2) + input_derivatives * theta_one_minus_theta)
    denominator = input_delta + (
        (input_derivatives + input_derivatives_plus_one - 2 * input_delta) * theta_one_minus_theta
    )
    outputs = input_cumheights + numerator / denominator
    derivative_numerator = input_delta.pow(2) * (
        input_derivatives_plus_one * theta.pow(2)
        + 2 * input_delta * theta_one_minus_theta
        + input_derivatives * (1 - theta).pow(2)
    )
    return outputs, torch.log(derivative_numerator) - 2 * torch.log(denominator)


def _sync_free_unconstrained_rqs(
    inputs, unnormalized_widths, unnormalized_heights, unnormalized_derivatives, inverse=False,
    tails="linear", tail_bound=1.0, min_bin_width=nflows_rqs.DEFAULT_MIN_BIN_WIDTH,
    min_bin_height=nflows_rqs.DEFAULT_MIN_BIN_HEIGHT,
    min_derivative=nflows_rqs.DEFAULT_MIN_DERIVATIVE,
):
    """Drop-in for nflows' `unconstrained_rational_quadratic_spline` with no CPU-GPU syncs.

    nflows evaluates the spline only on the entries inside [-tail_bound, tail_bound]
    (boolean-mask indexing, whose output size the CPU must wait for). Here it is
    evaluated on every entry, clamped into that interval, and the identity tail is
    selected afterwards with `torch.where`: identical outputs, log-determinants
    and gradients.
    """
    if tails != "linear":
        raise RuntimeError(f"{tails} tails are not implemented.")
    inside = (inputs >= -tail_bound) & (inputs <= tail_bound)
    unnormalized_derivatives = F.pad(unnormalized_derivatives, pad=(1, 1))
    constant = np.log(np.exp(1 - min_derivative) - 1)
    unnormalized_derivatives[..., 0] = constant
    unnormalized_derivatives[..., -1] = constant
    outputs, logabsdet = _rqs_without_checks(
        inputs.clamp(-tail_bound, tail_bound), unnormalized_widths, unnormalized_heights,
        unnormalized_derivatives, inverse, -tail_bound, tail_bound, -tail_bound, tail_bound,
        min_bin_width, min_bin_height, min_derivative,
    )
    return torch.where(inside, outputs, inputs), torch.where(inside, logabsdet, torch.zeros_like(logabsdet))


_LU_INDEX_CACHE: "weakref.WeakKeyDictionary[LULinear, tuple]" = weakref.WeakKeyDictionary()


def _sync_free_create_lower_upper(self: LULinear):
    """Drop-in for `LULinear._create_lower_upper` with no CPU-GPU syncs.

    nflows fills the triangular factors by indexing with NumPy arrays, which are
    copied to the GPU on every call. Here the flat indices are moved to the
    device once (cached per layer) and the entries placed with `scatter`.
    """
    n, ref = self.features, self.lower_entries
    cached = _LU_INDEX_CACHE.get(self)
    if cached is None or cached[0].device != ref.device:
        cached = tuple(
            torch.as_tensor(np.asarray(rows) * n + np.asarray(cols), dtype=torch.long, device=ref.device)
            for rows, cols in (self.lower_indices, self.upper_indices, self.diag_indices)
        )
        _LU_INDEX_CACHE[self] = cached
    lower_idx, upper_idx, diag_idx = cached
    lower = ref.new_zeros(n * n).scatter(0, lower_idx, self.lower_entries).view(n, n)
    lower = lower + torch.eye(n, dtype=ref.dtype, device=ref.device)
    upper = ref.new_zeros(n * n).scatter(0, upper_idx, self.upper_entries)
    upper = upper.scatter(0, diag_idx, self.upper_diag).view(n, n)
    return lower, upper


@contextlib.contextmanager
def sync_free_flow_ops(enabled: bool = True):
    """Within this block, nflows uses `_sync_free_unconstrained_rqs` and `_sync_free_create_lower_upper`."""
    original_rqs = nflows_splines.unconstrained_rational_quadratic_spline
    original_lu = LULinear._create_lower_upper
    if enabled:
        nflows_splines.unconstrained_rational_quadratic_spline = _sync_free_unconstrained_rqs
        LULinear._create_lower_upper = _sync_free_create_lower_upper
    try:
        yield
    finally:
        nflows_splines.unconstrained_rational_quadratic_spline = original_rqs
        LULinear._create_lower_upper = original_lu


@dataclass
class TrainingHistory:
    training_log_probs: list = field(default_factory=list)
    validation_log_probs: list = field(default_factory=list)
    epoch_durations_sec: list = field(default_factory=list)
    learning_rates: list = field(default_factory=list)
    # Per epoch: mean and largest total gradient norm (before clipping), and the
    # fraction of steps whose norm exceeded clip_max_norm (i.e. were clipped).
    grad_norm_means: list = field(default_factory=list)
    grad_norm_maxes: list = field(default_factory=list)
    clipped_fractions: list = field(default_factory=list)
    best_validation_log_prob: float = float("-inf")
    best_epoch: int = 0
    epochs_trained: int = 0

    def to_dict(self) -> dict:
        return asdict(self)


def build_density_estimator(config, theta_train: torch.Tensor, x_train: torch.Tensor) -> torch.nn.Module:
    """The network `run_sequential_snpe` trains, z-scored on the training data exactly as sbi does."""
    spec = config.training.density_estimator
    build_fun = posterior_nn(
        model=spec.model_type,
        embedding_net=build_embedding_net(config, x_train.shape[1]),
        hidden_features=spec.hidden_features,
        num_transforms=spec.num_transforms,
    )
    return build_fun(theta_train.cpu(), x_train.cpu())


def atomic_log_prob(net, theta: torch.Tensor, x: torch.Tensor, log_prior: torch.Tensor, rows: torch.Tensor,
                    num_atoms: int, generator: Optional[torch.Generator] = None) -> torch.Tensor:
    """SNPE_C's atomic log-prob of the proposal posterior for the batch `rows` (as sbi 0.22).

    For each row i, `num_atoms - 1` other rows of the batch are drawn uniformly
    without replacement as contrasting atoms; the result is
    u_i0 - logsumexp_j u_ij with u_ij = log q(theta_j | x_i) - log p(theta_j).
    `log_prior[n]` is the precomputed prior log-density of `theta[n]`. The atoms
    are drawn by sorting random keys (sbi uses torch.multinomial on a CPU
    matrix; same distribution), which is sync-free and can be recorded in a
    CUDA graph.
    """
    n = rows.shape[0]
    num_atoms = max(2, min(num_atoms, n))
    keys = torch.rand(n, n, device=rows.device, generator=generator)
    keys.fill_diagonal_(2.0)   # a row is never its own contrasting atom
    choices = keys.topk(num_atoms - 1, dim=1, largest=False).indices
    atoms = torch.cat([rows[:, None], rows[choices]], dim=1).reshape(-1)   # (n * num_atoms,)
    log_q = net.log_prob(theta[atoms], x[rows].repeat_interleave(num_atoms, dim=0)).reshape(n, num_atoms)
    u = log_q - log_prior[atoms].reshape(n, num_atoms)
    return u[:, 0] - torch.logsumexp(u, dim=1)


@torch.no_grad()
def mean_atomic_log_prob(net, theta, x, log_prior, idx, *, batch_size: int, num_atoms: int, seed: int = 0) -> float:
    """Average `atomic_log_prob` over rows `idx`, in batches of `batch_size` (atoms drawn within each,
    as sbi's validation does) with a fixed seed, so every epoch is scored on the same atoms."""
    was_training = net.training
    net.eval()
    generator = torch.Generator(device=theta.device).manual_seed(seed)
    total = torch.zeros((), device=theta.device, dtype=torch.float64)
    for start in range(0, len(idx), batch_size):
        rows = idx[start:start + batch_size]
        total += atomic_log_prob(net, theta, x, log_prior, rows, num_atoms, generator).double().sum()
    net.train(was_training)
    return total.item() / len(idx)


@torch.no_grad()
def mean_log_prob(net, theta: torch.Tensor, x: torch.Tensor, idx: torch.Tensor, chunk_size: int = 16384) -> float:
    """Average log q(theta | x) over rows `idx` (eval mode: running normalizers stay frozen)."""
    was_training = net.training
    net.eval()
    total = torch.zeros((), device=theta.device, dtype=torch.float64)
    for start in range(0, len(idx), chunk_size):
        rows = idx[start:start + chunk_size]
        total += net.log_prob(theta[rows], x[rows]).double().sum()
    net.train(was_training)
    return total.item() / len(idx)


def train_npe(
    net: torch.nn.Module,
    theta: torch.Tensor,
    x: torch.Tensor,
    train_idx: torch.Tensor,
    val_idx: torch.Tensor,
    *,
    batch_size: int,
    learning_rate: float,
    max_num_epochs: int,
    stop_after_epochs: int = 20,
    min_improvement: float = 0.0,
    clip_max_norm: Optional[float] = 5.0,
    lr_schedule: str = "constant",
    lr_decay_factor: float = 0.5,
    lr_decay_patience: int = 5,
    min_learning_rate: float = 1e-6,
    cosine_epochs: Optional[int] = None,
    generator: Optional[torch.Generator] = None,
    on_epoch: Optional[Callable[[TrainingHistory], None]] = None,
    sync_free: bool = True,
    cuda_graph: bool = False,
    loss: str = "mle",
    log_prior: Optional[torch.Tensor] = None,
    num_atoms: int = 10,
) -> TrainingHistory:
    """Train `net` on `(theta, x)[train_idx]`; returns its history.

    `loss="mle"` (round 0, theta from the prior): mean of -log q(theta | x).
    `loss="atomic"` (later rounds, theta from a proposal): SNPE_C's atomic loss
    with `num_atoms` atoms per row (`atomic_log_prob`); needs `log_prior`, the
    prior log-density of every `theta` row. Validation then uses the same
    atomic log-prob, with atoms fixed across epochs.

    `theta`, `x`, `train_idx` and `val_idx` should all live on the training
    device. Every epoch shuffles the training rows and drops the last partial
    batch (as sbi does); the validation log-prob is the exact mean over all
    `val_idx` rows. `net` ends with its best-epoch weights.

    `sync_free` swaps in nflows' sync-free equivalents (`sync_free_flow_ops`)
    for the duration of training. `cuda_graph` (CUDA only, needs `sync_free`) records the forward
    pass, backward pass and gradient clipping as a CUDA graph and replays it for
    every batch, removing the per-operation launch overhead; Adam then steps
    outside the graph, so the results match eager training exactly (graph-safe
    "capturable" Adam rounds differently, and that difference grows until it
    costs ~0.06 in validation log-prob).
    `lr_schedule="plateau"` multiplies the learning rate by `lr_decay_factor`
    after more than `lr_decay_patience` epochs without a validation gain of
    1e-3 (the rule of torch's `ReduceLROnPlateau`, mode "max", abs threshold),
    down to `min_learning_rate`. `lr_schedule="cosine"` lowers it from
    `learning_rate` to `min_learning_rate` along a half cosine over
    `cosine_epochs` epochs (default `max_num_epochs`), then holds it there.

    Training stops after `stop_after_epochs` epochs in which the validation
    log-prob never beat the last reference value by more than
    `min_improvement` (0 = sbi's rule); the best-epoch weights are kept either way.
    """
    if lr_schedule not in ("constant", "plateau", "cosine"):
        raise ValueError(f"unknown lr_schedule {lr_schedule!r}; expected 'constant', 'plateau' or 'cosine'")
    if cuda_graph and not (sync_free and theta.is_cuda):
        raise ValueError("cuda_graph needs sync_free=True and data on a CUDA device")
    if loss not in ("mle", "atomic"):
        raise ValueError(f"unknown loss {loss!r}; expected 'mle' or 'atomic'")
    if loss == "atomic" and log_prior is None:
        raise ValueError("loss='atomic' needs log_prior")
    with sync_free_flow_ops(sync_free):
        return _train_npe(
            net, theta, x, train_idx, val_idx, batch_size=batch_size, learning_rate=learning_rate,
            max_num_epochs=max_num_epochs, stop_after_epochs=stop_after_epochs,
            min_improvement=min_improvement, clip_max_norm=clip_max_norm, lr_schedule=lr_schedule,
            lr_decay_factor=lr_decay_factor, lr_decay_patience=lr_decay_patience,
            min_learning_rate=min_learning_rate, cosine_epochs=cosine_epochs or max_num_epochs,
            generator=generator, on_epoch=on_epoch, cuda_graph=cuda_graph,
            loss=loss, log_prior=log_prior, num_atoms=num_atoms,
        )


def _train_npe(net, theta, x, train_idx, val_idx, *, batch_size, learning_rate, max_num_epochs,
               stop_after_epochs, min_improvement, clip_max_norm, lr_schedule, lr_decay_factor,
               lr_decay_patience, min_learning_rate, cosine_epochs, generator, on_epoch,
               cuda_graph, loss, log_prior, num_atoms) -> TrainingHistory:
    device = theta.device
    params = [p for p in net.parameters() if p.requires_grad]
    optimizer = torch.optim.Adam(params, lr=learning_rate)

    def current_lr() -> float:
        return float(optimizer.param_groups[0]["lr"])

    def set_lr(value: float) -> None:
        for group in optimizer.param_groups:
            group["lr"] = value

    rows = torch.zeros(batch_size, dtype=torch.long, device=device)   # current batch's row indices
    loss_sum = torch.zeros((), device=device, dtype=torch.float64)
    grad_norm_sum = torch.zeros((), device=device, dtype=torch.float64)
    grad_norm_max = torch.zeros((), device=device)
    clipped_steps = torch.zeros((), device=device, dtype=torch.float64)
    clip_threshold = float("inf") if clip_max_norm is None else clip_max_norm

    def forward_backward() -> None:
        if loss == "atomic":
            losses = -atomic_log_prob(net, theta, x, log_prior, rows, num_atoms)
        else:
            losses = -net.log_prob(theta[rows], x[rows])
        losses.mean().backward()
        norm = clip_grad_norm_(params, max_norm=clip_threshold)   # inf: only measures the norm
        grad_norm_sum.add_(norm)
        torch.maximum(grad_norm_max, norm, out=grad_norm_max)
        clipped_steps.add_(norm > clip_threshold)
        loss_sum.add_(losses.detach().sum())

    net.train()
    graph = None
    if cuda_graph:
        # Warm-up passes on a side stream (required before recording), then record one;
        # the gradients live in the graph's memory and each replay overwrites them.
        # Warm-up and recording run the forward pass in training mode, so the network
        # (e.g. a running normalizer) is reset in place to its initial state afterwards.
        initial_state = copy.deepcopy(net.state_dict())
        rows.copy_(train_idx[:batch_size])
        side = torch.cuda.Stream(device)
        side.wait_stream(torch.cuda.current_stream(device))
        with torch.cuda.stream(side):
            for _ in range(3):
                optimizer.zero_grad(set_to_none=True)
                forward_backward()
        torch.cuda.current_stream(device).wait_stream(side)
        graph = torch.cuda.CUDAGraph()
        optimizer.zero_grad(set_to_none=True)
        with torch.cuda.graph(graph):
            forward_backward()
        net.load_state_dict(initial_state)

    n_train = len(train_idx)
    steps = n_train // batch_size
    history = TrainingHistory()
    best_state = copy.deepcopy(net.state_dict())
    epochs_without_improvement, stop_reference = 0, float("-inf")
    plateau_best, plateau_bad_epochs = float("-inf"), 0

    for epoch in range(1, max_num_epochs + 1):
        if lr_schedule == "cosine":
            progress = min(epoch - 1, cosine_epochs) / cosine_epochs
            set_lr(min_learning_rate + 0.5 * (learning_rate - min_learning_rate) * (1 + np.cos(np.pi * progress)))
        start = time.time()
        order = train_idx[torch.randperm(n_train, device=device, generator=generator)]
        for accumulator in (loss_sum, grad_norm_sum, grad_norm_max, clipped_steps):
            accumulator.zero_()
        for step in range(steps):
            rows.copy_(order[step * batch_size:(step + 1) * batch_size])
            if graph is not None:
                graph.replay()
            else:
                optimizer.zero_grad(set_to_none=True)
                forward_backward()
            optimizer.step()
        train_log_prob = -loss_sum.item() / (steps * batch_size)
        if loss == "atomic":
            val_log_prob = mean_atomic_log_prob(net, theta, x, log_prior, val_idx,
                                                batch_size=batch_size, num_atoms=num_atoms)
        else:
            val_log_prob = mean_log_prob(net, theta, x, val_idx)
        if not np.isfinite(train_log_prob):
            raise FloatingPointError(f"non-finite training log-prob at epoch {epoch}")

        history.learning_rates.append(current_lr())
        history.grad_norm_means.append(grad_norm_sum.item() / steps)
        history.grad_norm_maxes.append(grad_norm_max.item())
        history.clipped_fractions.append(clipped_steps.item() / steps)
        history.training_log_probs.append(train_log_prob)
        history.validation_log_probs.append(val_log_prob)
        history.epoch_durations_sec.append(time.time() - start)
        history.epochs_trained = epoch
        if val_log_prob > history.best_validation_log_prob:
            history.best_validation_log_prob, history.best_epoch = val_log_prob, epoch
            best_state = copy.deepcopy(net.state_dict())
        if val_log_prob > stop_reference + min_improvement:
            stop_reference, epochs_without_improvement = val_log_prob, 0
        else:
            epochs_without_improvement += 1
        if lr_schedule == "plateau":
            if val_log_prob > plateau_best + 1e-3:
                plateau_best, plateau_bad_epochs = val_log_prob, 0
            else:
                plateau_bad_epochs += 1
            if plateau_bad_epochs > lr_decay_patience:
                set_lr(max(current_lr() * lr_decay_factor, min_learning_rate))
                plateau_bad_epochs = 0
        if on_epoch is not None:
            on_epoch(history)
        if epochs_without_improvement >= stop_after_epochs:
            break

    net.load_state_dict(best_state)
    return history
