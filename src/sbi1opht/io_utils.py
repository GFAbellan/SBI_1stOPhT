"""Batch-fashion simulation storage (req #11): plain-`h5py` HDF5, no JLD2/Julia.

A "batch directory" (e.g. `outputs/<run_name>/simulations/round_<k>/`) holds
`batch_00000.h5`, `batch_00001.h5`, ... -- each an HDF5 file with `"data"`/
`"params"` datasets, mirroring the original `write_sample2`'s `(data, params)`
pairing -- plus one `manifest.json` describing the directory as a whole
(`{n_batches, batch_size, total_sims, data_length, param_names, config_hash}`).

The manifest's `config_hash` is an opaque string supplied by the caller (see
`config.Config.simulation_hash` once `config.py` exists) -- `io_utils` doesn't
need to know what determines simulation compatibility, only how to record and
compare it, via `check_manifest_compatible`. This is what lets
`run_sequential_sbi.py` safely decide whether pre-existing round-0 batches
(e.g. from an earlier `generate_simulations.py` run) may be reused, rather
than silently mixing simulations drawn under a different prior/template/grid
into the active sequential-SNPE run.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Sequence

import h5py
import numpy as np
import torch
from tqdm.auto import tqdm

_MANIFEST_NAME = "manifest.json"


def _to_numpy(array) -> np.ndarray:
    if isinstance(array, torch.Tensor):
        return array.detach().cpu().numpy()
    return np.asarray(array)


def write_batch(path, data, params, compression: str = "gzip") -> None:
    """Write one `(data, params)` batch to a single HDF5 file at `path`."""
    with h5py.File(path, "w") as fh:
        fh.create_dataset("data", data=_to_numpy(data), compression=compression)
        fh.create_dataset("params", data=_to_numpy(params), compression=compression)


def write_batches(
    directory,
    data,
    params,
    *,
    batch_size: int,
    param_names: Sequence[str],
    config_hash: str,
    compression: str = "gzip",
    show_progress: bool = True,
) -> dict:
    """Split `(data, params)` into `batch_size`-row chunks, write them, and write a manifest.

    `data`: `(N, data_length)`, `params`: `(N, len(param_names))` -- torch
    tensors or numpy arrays, rows aligned 1:1 (same convention as
    `write_sample2`'s `(data_total, params_total)` pairing).

    Clears any pre-existing `batch_*.h5`/`manifest.json` in `directory` first,
    so a re-run (e.g. resuming a round after a crash) can't leave stale
    higher-numbered batches that `load_all_batches` would silently include
    alongside the fresh ones -- each batch directory is namespaced per-round,
    so this is always safe to do unconditionally.

    Returns the manifest dict that was written (see `write_manifest`).
    """
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    for stale in directory.glob("batch_*.h5"):
        stale.unlink()
    (directory / _MANIFEST_NAME).unlink(missing_ok=True)

    data = _to_numpy(data)
    params = _to_numpy(params)
    n_total = data.shape[0]
    starts = list(range(0, n_total, batch_size))
    for k, start in enumerate(tqdm(starts, desc=f"writing batches -> {directory.name}", disable=not show_progress)):
        stop = min(start + batch_size, n_total)
        write_batch(directory / f"batch_{k:05d}.h5", data[start:stop], params[start:stop], compression=compression)

    return write_manifest(
        directory,
        n_batches=len(starts),
        batch_size=batch_size,
        total_sims=n_total,
        data_length=data.shape[1],
        param_names=param_names,
        config_hash=config_hash,
    )


def load_all_batches(directory) -> tuple[np.ndarray, np.ndarray]:
    """Glob `batch_*.h5` in `directory`, load, and concatenate -> `(data, params)`.

    Mirrors the `glob.glob("batch_*.jld2")` + load-and-`vcat` loop in
    `generate_data_and_train_bubble.ipynb`; sorted glob order matches the
    `batch_%05d` zero-padded naming so concatenation order is deterministic.
    """
    paths = sorted(Path(directory).glob("batch_*.h5"))
    if not paths:
        raise FileNotFoundError(f"No batch_*.h5 files found in {directory}")
    data, params = [], []
    for path in paths:
        with h5py.File(path, "r") as fh:
            data.append(fh["data"][...])
            params.append(fh["params"][...])
    return np.concatenate(data, axis=0), np.concatenate(params, axis=0)


def write_manifest(
    directory,
    *,
    n_batches: int,
    batch_size: int,
    total_sims: int,
    data_length: int,
    param_names: Sequence[str],
    config_hash: str,
) -> dict:
    """Write `manifest.json` describing a batch directory; returns the dict written."""
    manifest = {
        "n_batches": n_batches,
        "batch_size": batch_size,
        "total_sims": total_sims,
        "data_length": data_length,
        "param_names": list(param_names),
        "config_hash": config_hash,
    }
    with open(Path(directory) / _MANIFEST_NAME, "w") as fh:
        json.dump(manifest, fh, indent=2)
    return manifest


def read_manifest(directory) -> dict:
    """Read and return the `manifest.json` dict from `directory`."""
    with open(Path(directory) / _MANIFEST_NAME) as fh:
        return json.load(fh)


def check_manifest_compatible(manifest: dict, *, config_hash: str, param_names: Sequence[str], data_length: int) -> None:
    """Raise `ValueError` if `manifest` doesn't match the active run's config/shape.

    Called before reusing pre-existing simulation batches (e.g.
    `run_sequential_sbi.py` considering round-0 batches from an earlier
    `generate_simulations.py` run): a mismatch means those simulations were
    drawn under a different prior/template/frequency-grid and must not be
    silently mixed into the active sequential-SNPE run.
    """
    mismatches = []
    if manifest["config_hash"] != config_hash:
        mismatches.append(f"config_hash: stored {manifest['config_hash']!r} != active {config_hash!r}")
    if manifest["param_names"] != list(param_names):
        mismatches.append(f"param_names: stored {manifest['param_names']} != active {list(param_names)}")
    if manifest["data_length"] != data_length:
        mismatches.append(f"data_length: stored {manifest['data_length']} != active {data_length}")
    if mismatches:
        raise ValueError(
            "Pre-existing simulation batches are incompatible with the active config:\n  " + "\n  ".join(mismatches)
        )
