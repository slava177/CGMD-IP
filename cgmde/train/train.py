"""Train the proposal denoiser.

Data: :mod:`cgmde.train.data_loader` (instance-uniform sampling, iid or in epochs by
``TrainConfig.instance_order``, quality-weighted pool members, stratified levels,
independent masks, NELBO token weights, nonzero-capped batches). ``result.json``'s
``visits`` records how many times each training instance was trained on (``per_instance``,
in the store's entry order, with the total and the min / max over the usable ones).  Model:
:class:`cgmde.model.denoiser.Denoiser` with the feature widths of the
experiment's :class:`~cgmde.features.FeatureConfig`.  Loss:
:meth:`Denoiser.masked_nll` (sum over masked tokens of ``loss_weight * -log p(target)``
per graph, averaged over graphs).  Optimiser: AdamW (weight decay on matrices only),
linear warmup then cosine decay to ``0.1 * lr`` (or to ``TrainConfig.lr_final``) at
``steps``, gradient-norm clipping.

Validation every ``TrainConfig.val_every`` steps and at the end: masked NLL on up to
``val_instances`` validation instances at the fixed levels ``{K/4, K/2, 3K/4, K}``, one
deterministic mask per (instance, level), target = the pool's best member, reported per
masked token (``nll_per_token``) and per level, and as the NELBO-weighted per-graph loss
(``loss_per_graph``, comparable to training). ``best.pt`` is selected on the validation NLL
(on the training-loss window mean if there is no validation split). Validation reads the
model in ``eval`` mode under ``no_grad`` and draws its masks from its own seeded generators,
so it leaves the training trajectory, and hence ``last.pt``, unchanged.

Checkpoints (``best.pt`` / ``last.pt``, :func:`save_checkpoint`) store the model
state, the :class:`DenoiserConfig`, the feature widths, the :class:`FeatureConfig`,
the full :class:`ExperimentConfig` and its ``config_hash()``, step, seed, wall
seconds and the validation record. :func:`load_checkpoint` rebuilds the model and
checks the widths against the configuration.

Logs: ``train_log.jsonl`` (step and validation records), ``train_log.csv``,
``val_log.csv``, ``config.yaml``, ``run_meta.json``, ``result.json`` in ``out_dir``.
No environment-variable toggles. Every option comes from the ``ExperimentConfig`` or
an explicit keyword argument of :func:`train` that cannot change the trained model
(prefetch depth, graph worker processes, log period).
"""
from __future__ import annotations

import copy
import csv
import dataclasses
import json
import logging
import math
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch

from cgmde.config import ExperimentConfig
from cgmde.data.dataset import json_safe
from cgmde.diffusion import Schedule, mask_tokens, token_loss_weights
from cgmde.features import FeatureConfig, build_graph_dict, feature_widths
from cgmde.model.batch import GraphBatch
from cgmde.model.denoiser import Denoiser, DenoiserConfig
from cgmde.train.data_loader import (BatchPrefetcher, InstanceRecord, InstanceStore, ProcessBatchPrefetcher,
                                    TrainBatch, TrainSampler)

__all__ = ["CHECKPOINT_FORMAT", "CHECKPOINT_VERSION", "VAL_LEVEL_FRACTIONS",
           "SELECTION_METRICS", "TrainResult",
           "resolve_device", "make_model", "make_optimizer", "lr_at", "val_levels", "validation_examples",
           "evaluate_nll", "selection_key", "save_checkpoint", "load_checkpoint", "train"]

CHECKPOINT_FORMAT = "cgmde.train"
CHECKPOINT_VERSION = 1
#: Validation levels as fractions of K: {K/4, K/2, 3K/4, K}.
VAL_LEVEL_FRACTIONS = (0.25, 0.5, 0.75, 1.0)
#: Final learning-rate multiplier of the cosine decay.
LR_FLOOR_FRACTION = 0.1
_EMA = 0.98

_LOG = logging.getLogger("cgmde.train")


# ---------------------------------------------------------------------------
# small helpers
# ---------------------------------------------------------------------------
class _CallableLogger:
    """Adapter turning a plain ``callable(str)`` into the ``info/warning/error`` interface."""

    def __init__(self, fn: Callable[[str], None]):
        self.fn = fn

    def _emit(self, level: str, msg: str, *args: Any) -> None:
        self.fn(f"[{level}] " + (msg % args if args else msg))

    def info(self, msg: str, *args: Any) -> None:
        self._emit("info", msg, *args)

    def warning(self, msg: str, *args: Any) -> None:
        self._emit("warning", msg, *args)

    def error(self, msg: str, *args: Any) -> None:
        self._emit("error", msg, *args)


def _as_logger(log: Any) -> Any:
    if log is None:
        return _LOG
    if hasattr(log, "info") and hasattr(log, "warning"):
        return log
    if callable(log):
        return _CallableLogger(log)
    raise TypeError("log must be a logging.Logger-like object, a callable or None")


def resolve_device(spec: str | torch.device) -> torch.device:
    """``'auto'`` -> CUDA if available else CPU. ``'cuda'`` raises ``RuntimeError`` when
    CUDA is unavailable (a GPU job must not silently run on the CPU). Anything else is
    handed to ``torch.device``."""
    if isinstance(spec, torch.device):
        return spec
    s = str(spec)
    if s == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dev = torch.device(s)
    if dev.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("train.device asks for CUDA but torch.cuda.is_available() is False")
    return dev


def make_model(cfg: ExperimentConfig, feat_cfg: FeatureConfig, seed: int) -> Denoiser:
    """``Denoiser(DenoiserConfig(**feature_widths(feat_cfg), hidden, layers, head_hidden, dropout,
    use_global, encoder, heads=attn_heads, ffn_mult, attn_layers, gated_blocks), init_seed=seed)`` in training
    mode (the caller moves it to the device)."""
    m = cfg.model
    dcfg = DenoiserConfig(**feature_widths(feat_cfg), hidden=int(m.hidden), layers=int(m.layers),
                          head_hidden=int(m.head_hidden), dropout=float(m.dropout), use_global=bool(m.use_global),
                          encoder=str(m.encoder), heads=int(m.attn_heads), ffn_mult=int(m.ffn_mult),
                          attn_layers=int(m.attn_layers), gated_blocks=int(m.gated_blocks))
    return Denoiser(dcfg, init_seed=int(seed)).train()


def make_optimizer(model: torch.nn.Module, cfg: ExperimentConfig) -> torch.optim.AdamW:
    """AdamW with ``TrainConfig.lr`` / ``weight_decay``. Decay applies to parameters with
    ``ndim >= 2`` (weight matrices) only, biases and LayerNorm gains are not decayed."""
    decay = [p for p in model.parameters() if p.requires_grad and p.ndim >= 2]
    no_decay = [p for p in model.parameters() if p.requires_grad and p.ndim < 2]
    groups = [{"params": decay, "weight_decay": float(cfg.train.weight_decay)},
              {"params": no_decay, "weight_decay": 0.0}]
    return torch.optim.AdamW(groups, lr=float(cfg.train.lr), betas=(0.9, 0.999), eps=1e-8)


def lr_at(step: int, base_lr: float, steps: int, warmup: int, floor_fraction: float = LR_FLOOR_FRACTION) -> float:
    """Learning rate of optimisation step `step` (0-based): linear warmup
    ``base_lr * (step + 1) / warmup`` for ``step < warmup``, then cosine decay from
    ``base_lr`` to ``floor_fraction * base_lr`` at ``step = steps - 1`` (``floor_fraction``
    1 = constant after the warmup, 0 = decay to zero).

    Guarantees: strictly positive while ``floor_fraction > 0`` (0 reaches 0 at the last
    step only). Equals ``base_lr`` at the end of warmup. Monotone non-increasing
    afterwards. ``steps <= warmup`` gives pure warmup.
    """
    steps, warmup = int(steps), int(warmup)
    if step < warmup:
        return float(base_lr) * (step + 1) / max(1, warmup)
    span = max(1, steps - 1 - warmup)
    progress = min(1.0, max(0.0, (step - warmup) / span))
    return float(base_lr) * (floor_fraction + (1.0 - floor_fraction) * 0.5 * (1.0 + math.cos(math.pi * progress)))


def val_levels(K: int) -> list[int]:
    """Sorted distinct levels ``max(1, round(K * f))`` for ``f`` in :data:`VAL_LEVEL_FRACTIONS`."""
    return sorted({max(1, min(int(K), int(round(int(K) * f)))) for f in VAL_LEVEL_FRACTIONS})


def _chunks_by_nnz(items: list[Any], nnz_of: Callable[[Any], int], nnz_cap: int, max_items: int) -> list[list[Any]]:
    """Greedy in-order grouping under a nonzero cap and an item cap (a lone oversize item forms its own chunk)."""
    out: list[list[Any]] = []
    cur: list[Any] = []
    cur_nnz = 0
    for it in items:
        z = nnz_of(it)
        if cur and (cur_nnz + z > nnz_cap or len(cur) >= max_items):
            out.append(cur)
            cur, cur_nnz = [], 0
        cur.append(it)
        cur_nnz += z
    if cur:
        out.append(cur)
    return out


# ---------------------------------------------------------------------------
# validation: masked NLL at fixed levels
# ---------------------------------------------------------------------------
def validation_examples(records: list[InstanceRecord], cfg: ExperimentConfig, feat_cfg: FeatureConfig,
                        seed: int) -> list[dict]:
    """Deterministic validation examples: for every record and every level of
    :func:`val_levels` one mask drawn from ``default_rng([seed, record index, level])``,
    target = the pool's best member, NELBO weights per ``cfg.diffusion``.

    Returns dicts ``{'graph', 'record', 'level', 'n_masked', 'nnz'}`` in (record, level)
    order.  Guarantee: identical output for identical inputs, whatever was drawn before.
    """
    sched = Schedule(int(cfg.diffusion.K), cfg.diffusion.schedule)
    out: list[dict] = []
    for i, rec in enumerate(records):
        best = rec.best_index
        x0 = rec.solution(best)
        for k in val_levels(sched.K):
            rng = np.random.default_rng([int(seed), int(i), int(k)])
            mask = mask_tokens(rng, rec.n_tok, k, sched)
            lw = token_loss_weights(mask, k, sched, cfg.diffusion.loss_weighting, cfg.diffusion.hybrid_lambda)
            graph = build_graph_dict(rec.static, None, tok_mask=mask, x_visible=x0, target=rec.targets[best],
                                     loss_weight=lw, cfg=feat_cfg)
            out.append({"graph": graph, "record": rec, "level": int(k),
                        "n_masked": int(np.count_nonzero(graph["tok_masked"])), "nnz": rec.nnz})
    return out


@torch.no_grad()
def evaluate_nll(model: Denoiser, examples: list[dict], device: torch.device, nnz_cap: int,
                 max_graphs: int) -> dict:
    """Masked NLL of `examples` (from :func:`validation_examples`) in eval mode.

    Returns ``nll_per_token`` (sum over masked tokens of ``-log p(target)`` divided by
    their number), ``per_level`` (``{k: nll_per_token}``), ``loss_per_graph`` (the
    NELBO-weighted :meth:`Denoiser.masked_nll` summed over graphs / number of graphs),
    ``n_masked_tokens``, ``n_graphs``, ``n_instances``, ``seconds``.  The model's
    training/eval mode is restored.  Raises ``ValueError`` on an inadmissible target
    (a data bug, propagated from ``masked_nll``).
    """
    t0 = time.perf_counter()
    was_training = model.training
    model.eval()
    nll_sum: dict[int, float] = {}
    cnt: dict[int, int] = {}
    weighted_sum = 0.0
    n_graphs = 0
    try:
        for chunk in _chunks_by_nnz(examples, lambda e: e["nnz"], nnz_cap, max_graphs):
            batch = GraphBatch.collate([e["graph"] for e in chunk], device)
            lp = model.log_probs(batch)
            sel = batch.tok_masked
            if bool(sel.any()):
                weighted_sum += float(Denoiser.masked_nll(lp, batch)) * batch.n_graphs
                flat = batch.token_offsets()[sel] + batch.target[sel]
                nll = (-lp[flat]).double()
                levels = torch.as_tensor([e["level"] for e in chunk], device=device)[batch.tok_batch[sel]]
                for k in torch.unique(levels).tolist():
                    m = levels == k
                    nll_sum[int(k)] = nll_sum.get(int(k), 0.0) + float(nll[m].sum())
                    cnt[int(k)] = cnt.get(int(k), 0) + int(m.sum())
            n_graphs += batch.n_graphs
    finally:
        model.train(was_training)
    total = sum(nll_sum.values())
    n_masked = sum(cnt.values())
    return {"nll_per_token": total / n_masked if n_masked else float("nan"),
            "per_level": {int(k): nll_sum[k] / cnt[k] for k in sorted(nll_sum)},
            "loss_per_graph": weighted_sum / n_graphs if n_graphs else float("nan"),
            "n_masked_tokens": int(n_masked), "n_graphs": int(n_graphs),
            "n_instances": len({id(e["record"]) for e in examples}), "seconds": time.perf_counter() - t0}


#: Selection metrics in decreasing order of authority.
SELECTION_METRICS = ("nll", "train")


def selection_key(record: dict) -> tuple:
    """Sortable key of a validation record. Smaller is better.

    The first entry is the metric's RANK in :data:`SELECTION_METRICS`, so two records are always
    comparable (an NLL record beats a training-loss record, whatever the values). Within one metric:

    * ``nll``: ``(nll_per_token,)``.
    * ``train``: ``(train_loss_window,)``.

    ``record['selection']`` is set by the caller to ``SELECTION_METRICS[key[0]]``.
    ``None`` and NaN compare as ``+inf`` (i.e. worst).
    """
    def f(x: Any) -> float:
        return float("inf") if x is None or (isinstance(x, float) and math.isnan(x)) else float(x)

    nll = (record.get("nll") or {}).get("nll_per_token")
    if nll is not None and not math.isnan(float(nll)):
        return (0, f(nll))
    return (1, f(record.get("train_loss_window")))


# ---------------------------------------------------------------------------
# checkpoints
# ---------------------------------------------------------------------------
def save_checkpoint(path: str | os.PathLike, model: Denoiser, cfg: ExperimentConfig, feat_cfg: FeatureConfig,
                    step: int, seed: int, wall_s: float, train_wall_s: float, validation: dict | None,
                    extra: dict | None = None) -> None:
    """Write a training checkpoint with ``torch.save`` (loadable with ``weights_only=True``).

    Contents: ``format``, ``version``, ``model_state`` (CPU tensors), ``denoiser_config``,
    ``feature_widths``, ``feature_config``, ``experiment_config``, ``config_hash``
    (``cfg.config_hash()``), ``step``, ``seed``, ``wall_s``, ``train_wall_s``,
    ``validation`` (JSON-safe) and ``extra``.  Written to a temporary sibling and
    renamed, so a reader never sees a partial file.
    """
    path = Path(path)
    payload = {
        "format": CHECKPOINT_FORMAT, "version": CHECKPOINT_VERSION,
        "model_state": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        "denoiser_config": model.cfg.to_dict(), "feature_widths": feature_widths(feat_cfg),
        "feature_config": dataclasses.asdict(feat_cfg), "experiment_config": json_safe(cfg.to_dict()),
        "config_hash": cfg.config_hash(), "step": int(step), "seed": int(seed), "wall_s": float(wall_s),
        "train_wall_s": float(train_wall_s), "validation": json_safe(validation) if validation is not None else None,
        "extra": json_safe(extra or {}), "n_params": int(model.n_params()), "torch_version": str(torch.__version__),
    }
    tmp = path.with_name(f".tmp-{path.name}")
    torch.save(payload, tmp)
    os.replace(tmp, path)


def _restrict(full: dict, template: dict) -> dict:
    """`full` reduced to the key structure of `template`, recursively."""
    out = {}
    for k, tv in template.items():
        if k not in full:
            continue
        fv = full[k]
        out[k] = _restrict(fv, tv) if isinstance(tv, dict) and isinstance(fv, dict) else fv
    return out


def _added_keys(full: dict, template: dict, prefix: str = "") -> list[str]:
    """Dotted paths present in `full` but not in `template`."""
    out = []
    for k, fv in full.items():
        path = f"{prefix}{k}"
        if k not in template:
            out.append(path)
        elif isinstance(fv, dict) and isinstance(template[k], dict):
            out.extend(_added_keys(fv, template[k], prefix=f"{path}."))
    return out


def _hash_restricted(cfg: ExperimentConfig, stored: dict) -> str:
    """`cfg`'s hash computed over only the keys the checkpoint actually stored."""
    import hashlib
    import json as _json
    s = _json.dumps(_restrict(cfg.hash_dict(), stored), sort_keys=True, default=str)
    return hashlib.sha256(s.encode()).hexdigest()[:12]


def load_checkpoint(path: str | os.PathLike, device: torch.device | str = "cpu"
                    ) -> tuple[Denoiser, ExperimentConfig, FeatureConfig, dict]:
    """Rebuild ``(Denoiser, ExperimentConfig, FeatureConfig, meta)`` from :func:`save_checkpoint`.

    Checks: the file is a ``cgmde.train`` checkpoint. The stored feature widths equal
    ``feature_widths(feature_config)`` and the ``F_*`` fields of the stored denoiser
    config. The stored feature config equals ``cfg.model.feature_config()``. The config
    hash matches the stored experiment config.  Any mismatch raises ``ValueError``.  The
    model is on `device` in eval mode and reproduces the saved model's log-probs on
    the same device.  ``meta`` holds every other stored field (``step``, ``seed``,
    ``config_hash``, ``wall_s``, ``train_wall_s``, ``validation``, ``extra``, ...).
    """
    payload = torch.load(os.fspath(path), map_location="cpu", weights_only=True)
    if not isinstance(payload, dict) or payload.get("format") != CHECKPOINT_FORMAT:
        raise ValueError(f"{path}: not a {CHECKPOINT_FORMAT} checkpoint")
    cfg = ExperimentConfig.from_dict(payload["experiment_config"])
    feat_cfg = FeatureConfig(**payload["feature_config"])
    widths = feature_widths(feat_cfg)
    stored = {k: int(v) for k, v in payload["feature_widths"].items()}
    if stored != widths:
        raise ValueError(f"{path}: stored feature widths {stored} differ from feature_widths(FeatureConfig) {widths}")
    dcfg = DenoiserConfig.from_dict(payload["denoiser_config"])
    model_widths = {k: int(getattr(dcfg, k)) for k in widths}
    if model_widths != widths:
        raise ValueError(f"{path}: denoiser widths {model_widths} differ from the feature widths {widths}")
    if cfg.model.feature_config() != feat_cfg:
        raise ValueError(f"{path}: stored FeatureConfig {feat_cfg} differs from cfg.model.feature_config()")
    # Integrity check that tolerates ADDITIVE schema changes: it verifies that the stored configuration
    # was not altered. A field added to the schema later (with a default) is filled in by `from_dict`
    # and would change `cfg.config_hash()`, so the hash is recomputed over the stored dict's OWN key
    # structure: fields absent from the stored config are ignored, and every field that WAS stored must
    # still match exactly.
    stored_cfg_dict = payload.get("experiment_config") or {}
    if payload.get("config_hash") != _hash_restricted(cfg, stored_cfg_dict):
        raise ValueError(f"{path}: stored config_hash {payload.get('config_hash')} != hash of the "
                         f"stored config (the stored configuration was altered)")
    # a field that is hash-neutral at its default reproduces the behaviour without it by construction
    # (cgmde.config.HASH_NEUTRAL_AT_DEFAULT): filling it in is not worth a warning
    added = _added_keys(cfg.hash_dict(), stored_cfg_dict)
    if added:
        _LOG.warning("%s: config fields absent from the checkpoint, using their defaults: %s",
                     path, ", ".join(sorted(added)))
    model = Denoiser(dcfg)
    model.load_state_dict(payload["model_state"])
    model = model.to(torch.device(device)).eval()
    meta = {k: v for k, v in payload.items()
            if k not in ("model_state", "denoiser_config", "feature_config", "experiment_config", "feature_widths")}
    meta["denoiser_config"] = dcfg.to_dict()
    meta["feature_widths"] = widths
    return model, cfg, feat_cfg, meta


# ---------------------------------------------------------------------------
# training
# ---------------------------------------------------------------------------
@dataclass
class TrainResult:
    """What :func:`train` returns (also written as ``result.json``)."""

    out_dir: str
    steps_done: int
    losses: list[float]
    config_hash: str
    n_params: int
    wall_s: float
    train_wall_s: float
    best_step: int | None
    best_record: dict | None
    last_record: dict | None
    best_path: str
    last_path: str
    n_train_instances: int
    n_val_instances: int
    log_records: list[dict] = field(default_factory=list)

    def to_dict(self) -> dict:
        d = dataclasses.asdict(self)
        d.pop("log_records")
        return json_safe(d)


class _Writers:
    """JSONL + CSV log writers (opened in append mode, flushed per record)."""

    _TRAIN_COLS = ("step", "wall_s", "loss", "loss_window", "loss_ema", "lr", "grad_norm", "n_graphs", "n_tok",
                   "n_masked", "masked_frac", "tok_per_s", "level_min", "level_mean", "level_max", "level_q1",
                   "level_q2", "level_q3", "level_q4", "nnz")
    _VAL_COLS = ("step", "wall_s", "nll_per_token", "loss_per_graph", "selection_metric", "is_best")

    def __init__(self, out_dir: Path):
        self.jsonl = open(out_dir / "train_log.jsonl", "a", encoding="utf-8")
        new_train = not (out_dir / "train_log.csv").exists() or (out_dir / "train_log.csv").stat().st_size == 0
        new_val = not (out_dir / "val_log.csv").exists() or (out_dir / "val_log.csv").stat().st_size == 0
        self.train_csv = open(out_dir / "train_log.csv", "a", newline="", encoding="utf-8")
        self.val_csv = open(out_dir / "val_log.csv", "a", newline="", encoding="utf-8")
        self._train = csv.DictWriter(self.train_csv, fieldnames=self._TRAIN_COLS, extrasaction="ignore")
        self._val = csv.DictWriter(self.val_csv, fieldnames=self._VAL_COLS, extrasaction="ignore")
        if new_train:
            self._train.writeheader()
        if new_val:
            self._val.writeheader()

    def write(self, record: dict) -> None:
        rec = json_safe(record)
        self.jsonl.write(json.dumps(rec) + "\n")
        self.jsonl.flush()
        if rec.get("kind") == "train":
            row = dict(rec)
            hist = rec.get("level_hist") or {}
            row.update({f"level_{k}": v for k, v in hist.items()})
            self._train.writerow(row)
            self.train_csv.flush()
        elif rec.get("kind") == "val":
            nll = rec.get("nll") or {}
            self._val.writerow({"step": rec["step"], "wall_s": rec["wall_s"], "nll_per_token": nll.get("nll_per_token"),
                                "loss_per_graph": nll.get("loss_per_graph"),
                                "selection_metric": rec.get("selection"), "is_best": rec.get("is_best")})
            self.val_csv.flush()

    def close(self) -> None:
        for fh in (self.jsonl, self.train_csv, self.val_csv):
            fh.close()


def _level_hist(levels: np.ndarray, K: int) -> dict[str, int]:
    """Counts of levels in the four quarters ``(0, K/4], (K/4, K/2], (K/2, 3K/4], (3K/4, K]``."""
    edges = np.array([0.0, 0.25, 0.5, 0.75, 1.0]) * K
    idx = np.clip(np.searchsorted(edges, levels, side="left") - 1, 0, 3)
    counts = np.bincount(idx, minlength=4)
    return {f"q{i + 1}": int(counts[i]) for i in range(4)}


def train(cfg: ExperimentConfig, dataset_root: str | os.PathLike, families: list[str] | tuple[str, ...] | str,
          out_dir: str | os.PathLike, log: Any = None, *, max_instances: int | None = None, log_every: int = 50,
          prefetch: int = 2, verify_pools: bool = True, workers: int = 0) -> TrainResult:
    """Train for ``cfg.train.steps`` optimisation steps (module docstring).

    `families` are pooled (instance-uniform over their union). `max_instances` caps the
    number of TRAINING instances (round-robin over families, recorded in ``run_meta.json``
    and the checkpoints, outside the config hash). `log_every` is the step-log
    period. `prefetch` the depth of the background batch producer (0 = synchronous,
    the batch sequence is identical either way). `workers` > 0 builds the training
    graphs in that many forked processes (:class:`ProcessBatchPrefetcher`, queue depth
    ``max(1, prefetch)``. The batch sequence is again identical, recorded in
    ``run_meta.json`` as ``workers``). `verify_pools` re-verifies pool members on load.
    `log` is a ``logging.Logger``-like object, a ``callable(str)`` or ``None`` (module
    logger).

    Validation runs every ``cfg.train.val_every`` steps and always at the last step
    (``val_every <= 0`` means "only at the last step"). ``cfg.train.val_instances <= 0``
    disables the validation split altogether and falls back to selecting on the
    training-loss window.  `cfg` is never modified.

    Guarantees: deterministic data order and initialisation given ``cfg.train.seed``
    (the CUDA kernels themselves may be non-deterministic). ``best.pt`` and ``last.pt``
    exist on return (a validation always runs at the last step) and ``last.pt`` is
    written even when the loop raises or is interrupted. The checkpoints carry
    ``cfg.config_hash()``. Nothing from the validation split enters training.
    """
    log = _as_logger(log)
    cfg.validate()
    if isinstance(families, str):
        families = [families]
    families = list(families)
    if not families:
        raise ValueError("at least one family is required")
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    t_start = time.perf_counter()
    seed = int(cfg.train.seed)
    device = resolve_device(cfg.train.device)
    feat_cfg = cfg.model.feature_config()
    steps = int(cfg.train.steps)
    if steps < 1:
        raise ValueError("train.steps must be >= 1")
    warmup = int(cfg.train.warmup_steps)
    if warmup >= steps:
        warmup = max(1, steps // 2)
        log.warning("warmup_steps=%d >= steps=%d; clamping warmup to %d steps", cfg.train.warmup_steps, steps, warmup)
    base_lr = float(cfg.train.lr)
    lr_final = float(getattr(cfg.train, "lr_final", -1.0))
    floor_fraction = LR_FLOOR_FRACTION if lr_final < 0 else lr_final / base_lr   # TrainConfig.lr_final
    log_every = max(1, int(log_every))
    val_every = int(cfg.train.val_every)          # <= 0: validate only at the last step
    torch.manual_seed(seed)
    ss = np.random.SeedSequence(seed).spawn(2)               # sampler, validation masks
    seed_val = int(ss[1].generate_state(1)[0] % (2 ** 31))

    # -- data ------------------------------------------------------------------------------
    rho, beta = float(cfg.train.pool_rho), float(cfg.train.pool_beta)
    train_store = InstanceStore(dataset_root, families, "train", feat_cfg, rho, beta, max_instances=max_instances,
                                verify_pools=verify_pools, required=True, log=log)
    # `val_instances <= 0` disables the validation split entirely (an empty family list
    # gives an empty, consistent store rather than a store whose entries were cleared).
    val_families = families if int(cfg.train.val_instances) > 0 else []
    val_store = InstanceStore(dataset_root, val_families, "val", feat_cfg, rho, beta,
                              max_instances=int(cfg.train.val_instances) if cfg.train.val_instances > 0 else None,
                              verify_pools=verify_pools, required=False, log=log)
    if len(train_store) == 0:
        raise ValueError(f"no usable training instance for families {families} under {dataset_root}")
    sampler = TrainSampler(train_store, cfg, feat_cfg, ss[0], log=log)
    # graphs of each training entry in the batches that were TRAINED on (a skipped non-finite batch and the batches a
    # prefetcher planned ahead are not counted): result.json's "visits"
    visit_counts = np.zeros(len(train_store), dtype=np.int64)

    # -- model / optimiser ---------------------------------------------------------------------
    model = make_model(cfg, feat_cfg, seed).to(device)
    # a training-time memory/compute trade-off, outside the model config (see BipartiteEncoder)
    model.encoder.grad_checkpoint = bool(cfg.train.grad_checkpoint)
    opt = make_optimizer(model, cfg)
    # EMA shadow of the weights (train.ema_frac > 0, config.py TrainConfig): built AFTER the model and optimizer
    # (no random number is drawn), updated after every optimizer step, never fed back -- the raw trajectory and
    # last.pt / best.pt are exactly those of a run without it.
    ema_frac = float(getattr(cfg.train, "ema_frac", 0.0) or 0.0)
    if ema_frac < 0:
        raise ValueError("train.ema_frac must be >= 0")
    ema_model: Denoiser | None = None
    ema_decay_max = 0.0
    if ema_frac > 0:
        ema_model = copy.deepcopy(model).eval()
        for p_ in ema_model.parameters():
            p_.requires_grad_(False)
        ema_decay_max = 1.0 - 1.0 / max(1.0, ema_frac * steps)
    widths = feature_widths(feat_cfg)
    config_hash = cfg.config_hash()
    cfg.save_yaml(str(out / "config.yaml"))
    run_meta = {"config_hash": config_hash, "seed": seed, "device": str(device), "families": families,
                "dataset_root": os.fspath(dataset_root), "max_instances": max_instances, "steps": steps,
                "warmup_steps": warmup, "n_params": int(model.n_params()), "feature_widths": widths,
                "denoiser_config": model.cfg.to_dict(), "n_train_instances": len(train_store),
                "n_val_instances": len(val_store),
                "torch_version": str(torch.__version__), "started": time.strftime("%Y-%m-%dT%H:%M:%S")}
    if int(workers) > 0:                              # keys of options that are on
        run_meta["workers"] = int(workers)
    if ema_model is not None:
        run_meta["ema"] = {"ema_frac": ema_frac, "decay_max": ema_decay_max, "checkpoint": "last_ema.pt"}
    if sampler.instance_order != "iid":
        run_meta["instance_order"] = sampler.instance_order
    if lr_final >= 0:
        run_meta["lr_final"] = lr_final
    (out / "run_meta.json").write_text(json.dumps(json_safe(run_meta), indent=1), encoding="utf-8")
    log.info("training %s: %d params, %d train / %d val instances, device %s, hash %s", cfg.name, model.n_params(),
             len(train_store), len(val_store), device, config_hash)

    best_path, last_path = out / "best.pt", out / "last.pt"
    writers = _Writers(out)
    losses: list[float] = []
    log_records: list[dict] = []
    best_key: tuple | None = None
    best_step: int | None = None
    best_record: dict | None = None
    last_record: dict | None = None
    val_examples: list[dict] | None = None
    val_records: list[InstanceRecord] | None = None
    ema: float | None = None
    train_wall = 0.0
    n_skipped = 0
    consecutive_bad = 0
    win_loss: list[float] = []
    win_levels: list[np.ndarray] = []
    win_tok = win_masked = win_graphs = win_nnz = 0
    win_masked_frac: list[float] = []
    win_time = 0.0
    K = int(cfg.diffusion.K)

    def _validation_records() -> list[InstanceRecord]:
        nonlocal val_records
        if val_records is None:
            val_records = val_store.build_all() if len(val_store) else []
        return val_records

    def run_validation(step: int) -> dict:
        nonlocal val_examples, best_key, best_step, best_record, last_record
        t_v = time.perf_counter()
        recs = _validation_records()
        window = float(np.mean(win_loss)) if win_loss else (losses[-1] if losses else None)
        record: dict[str, Any] = {"kind": "val", "step": step, "wall_s": time.perf_counter() - t_start,
                                  "train_wall_s": train_wall, "n_val_instances": len(recs),
                                  "train_loss_window": window, "train_loss_ema": ema}
        if recs:
            if val_examples is None:
                val_examples = validation_examples(recs, cfg, feat_cfg, seed_val)
            record["nll"] = evaluate_nll(model, val_examples, device, int(cfg.train.batch_nnz_cap),
                                         int(cfg.train.max_batch_instances))
            if ema_model is not None:                 # descriptive only: best.pt is still selected on the raw weights
                record["nll_ema"] = evaluate_nll(ema_model, val_examples, device, int(cfg.train.batch_nnz_cap),
                                                 int(cfg.train.max_batch_instances))
        else:
            record["nll"] = None
            log.warning("no validation instances: selection falls back to the training-loss window mean")
        key = selection_key(record)
        record["selection"] = SELECTION_METRICS[key[0]]
        is_best = best_key is None or key < best_key
        record["is_best"] = is_best
        record["seconds"] = time.perf_counter() - t_v
        wall = time.perf_counter() - t_start
        if is_best:
            best_key, best_step, best_record = key, step, record
            save_checkpoint(best_path, model, cfg, feat_cfg, step, seed, wall, train_wall, record,
                            {"families": families, "max_instances": max_instances, "which": "best"})
        last_record = record
        writers.write(record)
        nll = record["nll"] or {}
        log.info("val step %d: nll/token %s loss/graph %s | %s best=%s (%.1fs)",
                 step, _fmt(nll.get("nll_per_token")), _fmt(nll.get("loss_per_graph")),
                 record["selection"], is_best, record["seconds"])
        return record

    step = 0
    if int(workers) > 0:
        it: BatchPrefetcher | ProcessBatchPrefetcher | None = ProcessBatchPrefetcher(sampler, int(workers),
                                                                                      max(1, int(prefetch)))
    else:
        it = BatchPrefetcher(sampler, prefetch) if prefetch > 0 else None
    try:
        while step < steps:
            t_s = time.perf_counter()
            batch: TrainBatch = it.next() if it is not None else sampler.next_batch()
            gb = GraphBatch.collate(batch.graphs, device)
            if step == 0:
                got = {"F_var": gb.F_var, "F_con": gb.F_con, "F_edge": gb.F_edge, "F_cand": gb.F_cand,
                       "F_global": gb.F_global}
                if got != widths:
                    raise ValueError(f"batch feature widths {got} differ from feature_widths(cfg) {widths}")
            lr = lr_at(step, base_lr, steps, warmup, floor_fraction)
            for grp in opt.param_groups:
                grp["lr"] = lr
            model.train()
            lp = model.log_probs(gb)
            loss = Denoiser.masked_nll(lp, gb)
            loss_val = float(loss.detach())
            if not math.isfinite(loss_val):
                n_skipped += 1
                consecutive_bad += 1
                log.warning("step %d: non-finite loss %r; skipping the update", step, loss_val)
                opt.zero_grad(set_to_none=True)
                if consecutive_bad >= 20:
                    raise FloatingPointError("20 consecutive non-finite losses; aborting")
                continue
            consecutive_bad = 0
            opt.zero_grad(set_to_none=True)
            loss.backward()
            if cfg.train.grad_clip and cfg.train.grad_clip > 0:
                gnorm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), float(cfg.train.grad_clip)))
            else:
                gnorm = float(torch.sqrt(sum((p.grad.detach() ** 2).sum() for p in model.parameters()
                                             if p.grad is not None)))
            opt.step()
            step += 1
            np.add.at(visit_counts, batch.instance_ids, 1)
            if ema_model is not None:
                d = min(ema_decay_max, (1.0 + step) / (10.0 + step))
                with torch.no_grad():
                    for pe, pr in zip(ema_model.parameters(), model.parameters()):
                        pe.lerp_(pr.detach(), 1.0 - d)
                    for be, br in zip(ema_model.buffers(), model.buffers()):
                        be.copy_(br)
            dt = time.perf_counter() - t_s
            train_wall += dt
            losses.append(loss_val)
            ema = loss_val if ema is None else _EMA * ema + (1 - _EMA) * loss_val
            win_loss.append(loss_val)
            win_levels.append(batch.levels)
            win_tok += int(batch.n_tok.sum())
            win_masked += int(batch.n_masked.sum())
            win_graphs += batch.n_graphs
            win_nnz += int(batch.nnz)
            win_masked_frac.append(batch.masked_fraction_mean())
            win_time += dt
            if step == 1 or step % log_every == 0 or step == steps:
                lv = np.concatenate(win_levels)
                rec = {"kind": "train", "step": step, "wall_s": time.perf_counter() - t_start, "loss": loss_val,
                       "loss_window": float(np.mean(win_loss)), "loss_ema": ema, "lr": lr, "grad_norm": gnorm,
                       "n_graphs": win_graphs, "n_tok": win_tok, "n_masked": win_masked,
                       "masked_frac": float(np.mean(win_masked_frac)), "tok_per_s": win_tok / max(win_time, 1e-9),
                       "level_min": int(lv.min()), "level_mean": float(lv.mean()), "level_max": int(lv.max()),
                       "level_hist": _level_hist(lv, K), "nnz": win_nnz, "n_skipped": n_skipped,
                       "window_steps": len(win_loss)}
                writers.write(rec)
                log_records.append(rec)
                log.info("step %d/%d loss %.4f (win %.4f) lr %.2e |g| %.2f tok/s %.0f masked %.2f levels %d-%d %s",
                         step, steps, loss_val, rec["loss_window"], lr, gnorm, rec["tok_per_s"], rec["masked_frac"],
                         rec["level_min"], rec["level_max"], rec["level_hist"])
                win_loss, win_levels, win_masked_frac = [], [], []
                win_tok = win_masked = win_graphs = win_nnz = 0
                win_time = 0.0
            if (val_every > 0 and step % val_every == 0) or step == steps:
                run_validation(step)
                if step < steps:
                    _save_last(last_path, model, cfg, feat_cfg, step, seed, t_start, train_wall, last_record,
                               families, max_instances)
                    if ema_model is not None:
                        _save_last(out / "last_ema.pt", ema_model, cfg, feat_cfg, step, seed, t_start, train_wall,
                                   last_record, families, max_instances, which="last_ema")
    finally:
        # last.pt is written here (not after the loop) so that an interrupted or failing
        # long run still keeps its latest weights. A failure to save never masks the
        # original exception.
        if it is not None:
            it.close()
        try:
            _save_last(last_path, model, cfg, feat_cfg, step, seed, t_start, train_wall, last_record,
                       families, max_instances)
        except Exception as exc:  # noqa: BLE001
            log.error("could not write %s: %s: %s", last_path, type(exc).__name__, exc)
        if ema_model is not None:
            try:
                _save_last(out / "last_ema.pt", ema_model, cfg, feat_cfg, step, seed, t_start, train_wall,
                           last_record, families, max_instances, which="last_ema")
            except Exception as exc:  # noqa: BLE001
                log.error("could not write %s: %s: %s", out / "last_ema.pt", type(exc).__name__, exc)
        writers.close()
    wall = time.perf_counter() - t_start
    result = TrainResult(out_dir=str(out), steps_done=step, losses=losses, config_hash=config_hash,
                         n_params=model.n_params(), wall_s=wall, train_wall_s=train_wall, best_step=best_step,
                         best_record=best_record, last_record=last_record,
                         best_path=str(best_path), last_path=str(last_path), n_train_instances=len(train_store),
                         n_val_instances=len(val_store), log_records=log_records)
    summary = result.to_dict()
    summary["train_store"] = train_store.stats()
    summary["val_store"] = val_store.stats()
    summary["sampler"] = {"n_batches": sampler.n_batches, "n_graphs": sampler.n_graphs}
    alive = train_store.alive_indices()
    trained = visit_counts[alive]
    summary["visits"] = {"instance_order": sampler.instance_order, "total": int(visit_counts.sum()),
                         "n_instances": int(alive.size), "n_unusable": int(len(train_store) - alive.size),
                         "per_instance_min": int(trained.min()) if trained.size else 0,
                         "per_instance_max": int(trained.max()) if trained.size else 0,
                         # every store entry in the store's order (manifest order, an unusable entry is 0)
                         "per_instance": [int(c) for c in visit_counts]}
    (out / "result.json").write_text(json.dumps(json_safe(summary), indent=1), encoding="utf-8")
    log.info("done: %d steps in %.1fs (train %.1fs), best step %s, checkpoints %s / %s; instance order %s, %d to %d "
             "trained visits per instance", step, wall, train_wall, best_step, best_path, last_path,
             sampler.instance_order, summary["visits"]["per_instance_min"], summary["visits"]["per_instance_max"])
    return result


def _save_last(path: Path, model: Denoiser, cfg: ExperimentConfig, feat_cfg: FeatureConfig, step: int, seed: int,
               t_start: float, train_wall: float, record: dict | None, families: list[str],
               max_instances: int | None, which: str = "last") -> None:
    save_checkpoint(path, model, cfg, feat_cfg, step, seed, time.perf_counter() - t_start, train_wall, record,
                    {"families": families, "max_instances": max_instances, "which": which})


def _fmt(x: Any) -> str:
    if x is None:
        return "-"
    try:
        return f"{float(x):.4f}"
    except (TypeError, ValueError):
        return str(x)
