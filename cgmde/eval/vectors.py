"""The K-sample vector sidecar: the solutions behind a shard's objective lists.

`scripts/sample_chains.py --save-vectors` writes, next to each output shard ``<prefix>_shard<S>.jsonl``,
the file ``<prefix>_shard<S>.vectors.npz``. For the JSONL row on line ``i`` (0-based) it holds

* ``x_<i>``    -- float64 array ``(k, n)``: row ``j`` is chain ``j``'s verified solution, NaN where the
  chain has none (the rows line up with the row's ``samples.objectives``).
* ``meta_<i>`` -- a 0-d string array holding JSON ``{line, family, instance, variant, ckpt, config_hash,
  seed, k, n, objectives}``, which identifies the row without reading the JSONL.

The row itself then carries ``vectors = {"file": <sidecar basename>, "key": "x_<i>"}``.

With `--save-drafts` (off by default) the sidecar also holds, for the same row,

* ``u_<i>``    -- float64 array ``(k, n)``: row ``j`` is chain ``j``'s UNVERIFIED draft
  (`cgmde.eval.run.decode_samples` ``return_drafts``): the verified solution where the chain has one
  (then equal to row ``j`` of ``x_<i>``), else its last full proposed assignment, NaN where the
  chain never proposed a value.

and the row's pointer gains ``"drafts_key": "u_<i>"``. ``x_<i>`` and ``meta_<i>`` are unchanged by it
(`load_vectors` never reads ``u_*``, and `load_drafts` returns the drafts under the same keys).

The file is a standard ``.npz`` (``np.load`` reads it), but it is written INCREMENTALLY: every row is
appended as two new zip members (three with drafts), so a job that dies mid-shard keeps the vectors
of every row it wrote, and the shard's vectors are never all in memory at once. Pure numpy / zipfile
/ json.
"""
from __future__ import annotations

import json
import os
import zipfile
from pathlib import Path
from typing import Any

import numpy as np

__all__ = ["append_drafts", "append_vectors", "load_drafts", "load_vectors", "sidecar_path"]


def sidecar_path(shard: str | os.PathLike) -> Path:
    """``<prefix>_shard<S>.jsonl`` -> ``<prefix>_shard<S>.vectors.npz`` (same directory)."""
    p = Path(shard)
    return p.with_name(p.name[:-len(".jsonl")] + ".vectors.npz" if p.name.endswith(".jsonl")
                       else p.name + ".vectors.npz")


def append_vectors(path: str | os.PathLike, line: int, x: np.ndarray, meta: dict[str, Any]) -> str:
    """Append row `line`'s ``(k, n)`` sample matrix and its metadata to the sidecar. Returns the key.

    Raises ``ValueError`` if the key already exists (a sidecar is written by one shard, once).
    """
    key = f"x_{int(line)}"
    arr = np.ascontiguousarray(np.asarray(x, dtype=np.float64))
    if arr.ndim != 2:
        raise ValueError(f"expected a (k, n) array, got shape {arr.shape}")
    info = dict(meta, line=int(line), k=int(arr.shape[0]), n=int(arr.shape[1]))
    with zipfile.ZipFile(path, mode="a", compression=zipfile.ZIP_DEFLATED, allowZip64=True) as zf:
        if f"{key}.npy" in zf.namelist():
            raise ValueError(f"{path}: {key} is already present")
        for name, val in ((key, arr), (f"meta_{int(line)}", np.array(json.dumps(info, default=str)))):
            with zf.open(f"{name}.npy", "w", force_zip64=True) as fh:
                np.lib.format.write_array(fh, val, allow_pickle=False)
    return key


def _append_member(path: str | os.PathLike, name: str, arr: np.ndarray) -> None:
    """Append one array as the zip member ``<name>.npy``. ``ValueError`` if it already exists."""
    with zipfile.ZipFile(path, mode="a", compression=zipfile.ZIP_DEFLATED, allowZip64=True) as zf:
        if f"{name}.npy" in zf.namelist():
            raise ValueError(f"{path}: {name} is already present")
        with zf.open(f"{name}.npy", "w", force_zip64=True) as fh:
            np.lib.format.write_array(fh, arr, allow_pickle=False)


def append_drafts(path: str | os.PathLike, line: int, u: np.ndarray) -> str:
    """Append row `line`'s ``(k, n)`` draft matrix as ``u_<line>``. Returns the key.

    Called after `append_vectors` for the same line (the drafts are identified through that row's
    ``meta_<line>``). Raises ``ValueError`` if the key already exists or `u` is not 2-D.
    """
    key = f"u_{int(line)}"
    arr = np.ascontiguousarray(np.asarray(u, dtype=np.float64))
    if arr.ndim != 2:
        raise ValueError(f"expected a (k, n) array, got shape {arr.shape}")
    _append_member(path, key, arr)
    return key


def load_drafts(path: str | os.PathLike) -> dict[tuple, tuple[np.ndarray, dict]]:
    """``{(family, instance, variant, ckpt, config_hash, seed): (U (k, n), meta)}`` for the rows of one
    sidecar that have drafts (``u_<line>``). Keys and `meta` exactly as in `load_vectors`.

    Rows written without `--save-drafts` are simply absent. Raises ``ValueError`` on a duplicate key.
    """
    out: dict[tuple, tuple[np.ndarray, dict]] = {}
    with np.load(path, allow_pickle=False) as z:
        names = set(z.files)
        for name in z.files:
            if not name.startswith("meta_"):
                continue
            meta = json.loads(str(z[name]))
            if f"u_{meta['line']}" not in names:
                continue
            key = (meta.get("family"), meta.get("instance"), meta.get("variant"), meta.get("ckpt"),
                   meta.get("config_hash"), meta.get("seed"))
            if key in out:
                raise ValueError(f"{path}: duplicate rows for {key}")
            out[key] = (z[f"u_{meta['line']}"], meta)
    return out


def load_vectors(path: str | os.PathLike) -> dict[tuple, tuple[np.ndarray, dict]]:
    """``{(family, instance, variant, ckpt, config_hash, seed): (X (k, n), meta)}`` of one sidecar.

    The key is the rows' deduplication key. `ckpt` is part of it because two checkpoints trained
    with the same configuration on different data share every config hash, and one shard may hold
    both.
    Raises ``ValueError`` on a duplicate key (two rows of one shard with the same identity).
    """
    out: dict[tuple, tuple[np.ndarray, dict]] = {}
    with np.load(path, allow_pickle=False) as z:
        for name in z.files:
            if not name.startswith("meta_"):
                continue
            meta = json.loads(str(z[name]))
            key = (meta.get("family"), meta.get("instance"), meta.get("variant"), meta.get("ckpt"),
                   meta.get("config_hash"), meta.get("seed"))
            if key in out:
                raise ValueError(f"{path}: duplicate rows for {key}")
            out[key] = (z[f"x_{meta['line']}"], meta)
    return out
