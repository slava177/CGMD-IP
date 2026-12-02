"""In-process training data pipeline of the denoiser.

The pipeline turns a dataset root plus a list of families into a stream of
collate-ready single-graph dicts:

1. **Instance-uniform sampling** (instances are sampled uniformly before their
   solutions).  Every usable training instance of every requested
   family is one entry of an :class:`InstanceStore`. A draw picks an entry uniformly,
   whatever the size of its pool.  Unusable entries (no pool file, or an empty pool such as
   that of a proven infeasible instance) are excluded once, up front, so the uniform set is
   known exactly and logged.  ``TrainConfig.instance_order`` picks how: "iid" (the
   default) draws every instance independently, with replacement. "epoch" draws them
   in epochs, each a fresh permutation of the usable entries from the same generator,
   so every instance is drawn exactly once per epoch.
2. **Pool member** by :func:`cgmde.data.pool.quality_weights` (rho, beta of the
   experiment config), recomputed once per instance and cached.
3. **Level** ``k`` by :func:`cgmde.diffusion.sample_levels` (one level per graph of
   the batch, stratified over the batch when configured).
4. **Mask** by :func:`cgmde.diffusion.mask_tokens` (independent per token with
   probability ``1 - alpha_k``) and per-token weights by
   :func:`cgmde.diffusion.token_loss_weights`.
5. **Graph dict** by the training path of :func:`cgmde.features.build_graph_dict`
   from the instance's cached :class:`~cgmde.features.StaticFeatures` (built once per
   instance, including the root LP when the feature config asks for it, and the LP wall
   time is recorded once per instance).

Batches are capped by total nonzeros (``TrainConfig.batch_nnz_cap``) and by the
number of graphs (``TrainConfig.max_batch_instances``).  Draws are consumed strictly
in order: an instance that does not fit into the current batch opens the next one
instead of being discarded, so the realised marginal over instances stays exactly
uniform even when instance sizes differ widely.

Everything is deterministic given the ``seed`` handed to :class:`TrainSampler`
(one ``numpy.random.Generator`` drives instance, member, level and mask draws in a
fixed order).  There is no ``DataLoader``.  The optional :class:`BatchPrefetcher`
runs the sampler in one background thread. The optional
:class:`ProcessBatchPrefetcher` draws every random quantity of a batch in the parent
(:meth:`TrainSampler.plan_batch`, the same generator calls in the same order) and
only builds the graph dicts (step 5, which consumes no randomness) in forked worker
processes, for feature paths too slow for one thread (propagated training states).
Both preserve the sampler's order and produce the same batches as
:meth:`TrainSampler.next_batch`, so results do not depend on whether they are used.
"""
from __future__ import annotations

import collections
import dataclasses
import logging
import multiprocessing
import queue
import threading
import time
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import numpy as np

from cgmde.config import INSTANCE_ORDERS, ExperimentConfig
from cgmde.data.dataset import Dataset, list_families
from cgmde.data.pool import SolutionPool, quality_weights
from cgmde.diffusion import Schedule, mask_tokens, sample_levels, token_loss_weights
from cgmde.features import FeatureConfig, StaticFeatures, build_graph_dict, build_static, encode_solution, root_lp
from cgmde.instance import Instance

__all__ = ["DataError", "InstanceEntry", "InstanceRecord", "InstanceStore", "TrainBatch", "TrainSampler",
           "BatchPlan", "BatchPrefetcher", "ProcessBatchPrefetcher", "enumerate_entries", "build_record"]

_LOG = logging.getLogger("cgmde.train.data")


class DataError(ValueError):
    """An instance / pool that cannot be used for training (a data bug, never a statistic)."""


# ---------------------------------------------------------------------------
# entries (cheap, eager) and records (built once, cached)
# ---------------------------------------------------------------------------
@dataclass
class InstanceEntry:
    """One usable instance of a split: identity, file path and its (non-empty) pool."""

    family: str
    split: str
    name: str
    inst_path: Path
    pool: SolutionPool


@dataclass
class InstanceRecord:
    """Everything the sampler needs for one instance, built once and cached.

    ``pool`` holds only the members that passed :meth:`Instance.verify` (when
    verification is on) and are representable by the token spec. ``targets[p]`` is the
    clean candidate position per token of member ``p`` (``encode_solution``).
    ``weights`` are the quality weights of the kept members. ``lp`` is the
    root-LP triple handed to :func:`build_static` (``None`` when LP features are off or
    the LP failed) and ``lp_seconds`` its wall time (charged once per instance).
    """

    entry: InstanceEntry
    inst: Instance
    pool: SolutionPool
    static: StaticFeatures
    targets: np.ndarray                 # (P, T) int64
    weights: np.ndarray                 # (P,) float64, sums to 1
    lp: tuple[np.ndarray, np.ndarray, np.ndarray] | None
    lp_seconds: float
    build_seconds: float
    n_dropped: int

    @property
    def n_tok(self) -> int:
        return int(self.static.n_tokens)

    @property
    def nnz(self) -> int:
        return int(self.inst.nnz)

    @property
    def n_members(self) -> int:
        return int(len(self.pool))

    @property
    def best_index(self) -> int:
        return self.pool.best_index()

    def solution(self, p: int) -> np.ndarray:
        """Member ``p`` as a float64 vector (the ``x_visible`` of the training path)."""
        return self.pool.X[int(p)].astype(np.float64)


def enumerate_entries(root: str | Path, families: list[str] | tuple[str, ...], split: str,
                      max_instances: int | None = None, required: bool = True,
                      log: logging.Logger | None = None) -> list[InstanceEntry]:
    """List the usable instances of `split` over all `families`, interleaved round-robin.

    Usable = an instance file with a pool file holding at least one member.  Pools
    are read here (they are small). Instances are loaded later by
    :func:`build_record`.  With `required` a family without instances in `split`
    raises ``FileNotFoundError`` (naming the families present under `root`),
    otherwise it is skipped with a warning.  `max_instances` keeps the first that
    many entries of the round-robin order (so every family stays represented).
    Guarantees: deterministic order (family order as given, names in dataset
    order). No entry has an empty pool.
    """
    log = log or _LOG
    root = Path(root)
    per_family: list[list[InstanceEntry]] = []
    for fam in families:
        ds = Dataset(root, fam, split, cache_size=0)
        if len(ds) == 0:
            msg = (f"no instances for family {fam!r}, split {split!r} under {root} "
                   f"(families present: {list_families(root)})")
            if required:
                raise FileNotFoundError(msg)
            log.warning("%s; skipping this family for split %r", msg, split)
            continue
        ents: list[InstanceEntry] = []
        n_no_pool = n_empty = 0
        for i, name in enumerate(ds.names):
            ip, pp = ds.paths(i)
            if not pp.exists():
                n_no_pool += 1
                continue
            pool = SolutionPool.load(pp)
            if len(pool) == 0:
                n_empty += 1
                continue
            ents.append(InstanceEntry(fam, split, name, ip, pool))
        log.info("split %s / family %s: %d instances, %d usable (%d without pool, %d with empty pool)",
                 split, fam, len(ds), len(ents), n_no_pool, n_empty)
        per_family.append(ents)
    out: list[InstanceEntry] = []
    longest = max((len(e) for e in per_family), default=0)
    for k in range(longest):
        for ents in per_family:
            if k < len(ents):
                out.append(ents[k])
    if max_instances is not None:
        if max_instances < 1:
            raise ValueError("max_instances must be >= 1")
        out = out[:int(max_instances)]
    return out


def build_record(entry: InstanceEntry, feat_cfg: FeatureConfig, rho: float, beta: float,
                 verify_pools: bool = True, lp_time_limit: float | None = None) -> InstanceRecord:
    """Load the instance, solve the root LP (iff ``feat_cfg.lp_features``), build the
    static features, check and encode the pool members and compute their quality weights.

    Members failing ``inst.verify`` (with `verify_pools`) or not representable by the
    token spec are dropped and counted in ``n_dropped``.  Raises :class:`DataError`
    when the instance has no decision token or no usable member is left.
    Deterministic. The entry's pool is not modified.
    """
    t0 = time.perf_counter()
    inst = Instance.load_npz(str(entry.inst_path))
    lp = None
    lp_seconds = 0.0
    if feat_cfg.lp_features:
        t_lp = time.perf_counter()
        lp = root_lp(inst, time_limit=lp_time_limit)
        lp_seconds = time.perf_counter() - t_lp
    static = build_static(inst, feat_cfg) if lp is None else build_static(inst, feat_cfg, *lp)
    if static.n_tokens == 0:
        raise DataError(f"{entry.family}/{entry.split}/{entry.name}: the instance has no decision token")
    keep: list[int] = []
    targets: list[np.ndarray] = []
    for p in range(len(entry.pool)):
        x = entry.pool.X[p].astype(np.float64)
        if verify_pools and not inst.verify(x)[0]:
            continue
        try:
            targets.append(encode_solution(static, x))
        except ValueError:
            continue
        keep.append(p)
    if not keep:
        raise DataError(f"{entry.family}/{entry.split}/{entry.name}: no verified, representable pool member")
    pool = entry.pool.subset(np.asarray(keep, dtype=np.int64))
    weights = quality_weights(pool.objs, rho=rho, beta=beta)
    return InstanceRecord(entry=entry, inst=inst, pool=pool, static=static,
                          targets=np.stack(targets).astype(np.int64), weights=weights, lp=lp,
                          lp_seconds=lp_seconds, build_seconds=time.perf_counter() - t0,
                          n_dropped=len(entry.pool) - len(keep))


class InstanceStore:
    """The usable instances of one split (all requested families pooled) with a
    per-instance cache of :class:`InstanceRecord` built on first access.

    ``len(store)`` is the number of entries (the uniform sampling set).
    :meth:`get` builds and caches the record of entry ``i`` (raising
    :class:`DataError` and marking the entry dead when it is unusable).
    :meth:`alive_indices` lists the entries not marked dead. :meth:`build_all`
    warms the cache. :meth:`stats` reports build / LP times and drop counts.
    """

    def __init__(self, root: str | Path, families: list[str] | tuple[str, ...], split: str,
                 feat_cfg: FeatureConfig, rho: float = 0.2, beta: float = 2.0, *,
                 max_instances: int | None = None, verify_pools: bool = True, required: bool = True,
                 lp_time_limit: float | None = None, log: logging.Logger | None = None):
        self.root = Path(root)
        self.families = list(families)
        self.split = str(split)
        self.feat_cfg = feat_cfg
        self.rho, self.beta = float(rho), float(beta)
        self.verify_pools = bool(verify_pools)
        self.lp_time_limit = lp_time_limit
        self.log = log or _LOG
        self.entries: list[InstanceEntry] = enumerate_entries(root, families, split, max_instances, required, self.log)
        self._records: list[InstanceRecord | None] = [None] * len(self.entries)
        self._alive = np.ones(len(self.entries), dtype=bool)
        self._lock = threading.Lock()

    def __len__(self) -> int:
        return len(self.entries)

    def __repr__(self) -> str:
        return f"InstanceStore(split={self.split!r}, families={self.families}, n={len(self)}, built={self.n_built})"

    @property
    def n_built(self) -> int:
        return sum(r is not None for r in self._records)

    def alive_indices(self) -> np.ndarray:
        return np.flatnonzero(self._alive)

    def get(self, i: int) -> InstanceRecord:
        """The record of entry `i` (built on first call).  Raises :class:`DataError`
        for an unusable entry (which is then excluded from :meth:`alive_indices`)."""
        i = int(i)
        rec = self._records[i]
        if rec is not None:
            return rec
        if not self._alive[i]:
            e = self.entries[i]
            raise DataError(f"{e.family}/{e.split}/{e.name} was marked unusable")
        with self._lock:
            rec = self._records[i]
            if rec is not None:
                return rec
            try:
                rec = build_record(self.entries[i], self.feat_cfg, self.rho, self.beta, self.verify_pools,
                                   self.lp_time_limit)
            except DataError:
                self._alive[i] = False
                raise
            if rec.n_dropped:
                e = self.entries[i]
                self.log.warning("%s/%s/%s: dropped %d of %d pool members (failed verification or not representable)",
                                 e.family, e.split, e.name, rec.n_dropped, len(e.pool))
            self._records[i] = rec
            return rec

    def prebuild(self) -> int:
        """Build and cache every record that builds, WITHOUT marking unusable entries dead.

        Used before forking worker processes (:class:`ProcessBatchPrefetcher`) so that they
        share the records copy-on-write.  An entry that fails to build is left alive and
        unbuilt: the sampler discovers it when it is drawn, exactly as without prebuilding
        (:meth:`get` then raises and marks it), so the draw sequence is unchanged.  Returns
        the number of records built by this call.
        """
        n = 0
        for i in range(len(self.entries)):
            if self._records[i] is not None or not self._alive[i]:
                continue
            with self._lock:
                try:
                    rec = build_record(self.entries[i], self.feat_cfg, self.rho, self.beta, self.verify_pools,
                                       self.lp_time_limit)
                except DataError:
                    continue
                if rec.n_dropped:
                    e = self.entries[i]
                    self.log.warning("%s/%s/%s: dropped %d of %d pool members (failed verification or not "
                                     "representable)", e.family, e.split, e.name, rec.n_dropped, len(e.pool))
                self._records[i] = rec
                n += 1
        return n

    def build_all(self) -> list[InstanceRecord]:
        """Build every entry. Unusable ones are logged and skipped.  Returns the alive records in order."""
        out: list[InstanceRecord] = []
        for i in range(len(self.entries)):
            try:
                out.append(self.get(i))
            except DataError as exc:
                self.log.warning("skipping unusable instance: %s", exc)
        return out

    def stats(self) -> dict:
        """Counts and accumulated build / LP seconds over the records built so far."""
        recs = [r for r in self._records if r is not None]
        return {"n_entries": len(self.entries), "n_alive": int(self._alive.sum()), "n_built": len(recs),
                "lp_seconds": float(sum(r.lp_seconds for r in recs)),
                "build_seconds": float(sum(r.build_seconds for r in recs)),
                "n_lp_failed": int(sum(1 for r in recs if self.feat_cfg.lp_features and r.lp is None)),
                "n_members_dropped": int(sum(r.n_dropped for r in recs)),
                "n_members": int(sum(r.n_members for r in recs)),
                "families": {f: int(sum(1 for e in self.entries if e.family == f)) for f in self.families}}


# ---------------------------------------------------------------------------
# batches
# ---------------------------------------------------------------------------
@dataclass
class TrainBatch:
    """Single-graph dicts of one training batch plus the sampling metadata.

    ``graphs[g]`` is the dict for :meth:`GraphBatch.collate`, ``instance_ids[g]`` the
    store index, ``member_ids[g]`` the pool member (index into the record's kept
    pool), ``levels[g]`` the level ``k``. ``n_tok`` / ``n_masked`` are per graph.
    """

    graphs: list[dict]
    instance_ids: np.ndarray
    member_ids: np.ndarray
    levels: np.ndarray
    n_tok: np.ndarray
    n_masked: np.ndarray
    nnz: int

    @property
    def n_graphs(self) -> int:
        return len(self.graphs)

    def masked_fraction_mean(self) -> float:
        """Mean over graphs of ``n_masked / n_tok``."""
        return float(np.mean(self.n_masked / np.maximum(self.n_tok, 1))) if self.n_graphs else 0.0


@dataclass
class BatchPlan:
    """Every random draw of one batch (:meth:`TrainSampler.plan_batch`). Building its graphs
    (:meth:`TrainSampler.build_example`) consumes no randomness."""

    instance_ids: np.ndarray
    records: list
    members: np.ndarray
    levels: np.ndarray
    masks: list
    loss_weights: list
    nnz: int


#: per process: propagated training states rebuilt without propagation (see :func:`_build_graph`)
_PROPAGATION_FALLBACKS = 0
_MAX_PROPAGATION_FALLBACKS = 100


def _build_graph(rec: InstanceRecord, member: int, mask: np.ndarray, lw: np.ndarray,
                 feat_cfg: FeatureConfig) -> dict:
    """Step 5 of the module docstring for one drawn (member, mask, weights): deterministic.

    With ``propagate_training_states``, :func:`build_graph_dict` raises when sound propagation
    contradicts the label or prunes its visible part (a data or tolerance problem).  One such
    state must not abort a long run, which cannot resume: it
    is rebuilt WITHOUT propagation, with a warning naming it, and more than
    ``_MAX_PROPAGATION_FALLBACKS`` of them in one process raise (the problem is systematic).
    """
    kw = dict(tok_mask=mask, x_visible=rec.solution(member), target=rec.targets[member], loss_weight=lw)
    try:
        return build_graph_dict(rec.static, None, cfg=feat_cfg, **kw)
    except ValueError as exc:
        msg = str(exc)
        if not feat_cfg.propagate_training_states or not ("sound implication" in msg or "pruned" in msg):
            raise
        global _PROPAGATION_FALLBACKS
        _PROPAGATION_FALLBACKS += 1
        if _PROPAGATION_FALLBACKS > _MAX_PROPAGATION_FALLBACKS:
            raise RuntimeError(f"more than {_MAX_PROPAGATION_FALLBACKS} propagated training states contradicted "
                               f"their labels in one process: systematic, stopping (last: {msg})") from exc
        warnings.warn(f"training state of {rec.entry.name} member {member}: {msg}; built without propagation "
                      f"(fallback {_PROPAGATION_FALLBACKS} in this process)", RuntimeWarning, stacklevel=2)
        plain = dataclasses.replace(feat_cfg, propagate_training_states=False, train_state_dual_fixing=False,
                                    train_state_implied_visible=False)
        return build_graph_dict(rec.static, None, cfg=plain, **kw)


class TrainSampler:
    """Training sampling: instance (uniform) -> pool member (quality weights) ->
    level (stratified) -> mask -> graph dict. Batches capped by nonzeros and graph count.

    `seed` may be an int or a ``numpy.random.SeedSequence``. All randomness comes from
    the one generator built from it.  Guarantees: with ``train.instance_order`` "iid"
    the instance draws are iid uniform over ``store.alive_indices()``. With "epoch"
    they run through epochs, each a permutation of ``store.alive_indices()`` drawn
    (``rng.permutation``) when the previous one is used up, so every alive instance is
    drawn exactly once per epoch (an entry that turns out unusable is skipped and
    left out of later epochs). Every draw is used exactly once, in order (an instance
    that does not fit the current batch starts the next one. A batch may span two
    epochs). A batch has at least one graph even when that graph alone exceeds
    ``batch_nnz_cap`` (logged once). ``levels`` come from one :func:`sample_levels`
    call per batch.
    """

    def __init__(self, store: InstanceStore, cfg: ExperimentConfig, feat_cfg: FeatureConfig,
                 seed: int | np.random.SeedSequence, log: logging.Logger | None = None):
        if len(store) == 0:
            raise ValueError("the training store has no usable instance")
        self.store = store
        self.cfg = cfg
        self.feat_cfg = feat_cfg
        self.rng = np.random.default_rng(seed)
        self.schedule = Schedule(int(cfg.diffusion.K), cfg.diffusion.schedule)
        self.nnz_cap = int(cfg.train.batch_nnz_cap)
        self.max_graphs = int(cfg.train.max_batch_instances)
        if self.nnz_cap < 1 or self.max_graphs < 1:
            raise ValueError("batch_nnz_cap and max_batch_instances must be >= 1")
        self.instance_order = str(getattr(cfg.train, "instance_order", "iid"))
        if self.instance_order not in INSTANCE_ORDERS:
            raise ValueError(f"train.instance_order={self.instance_order!r} not in {INSTANCE_ORDERS}")
        self._perm = np.empty(0, dtype=np.int64)     # "epoch": the current epoch's order and the next position in it
        self._pos = 0
        self.epochs_started = 0
        self.log = log or _LOG
        self._pending: int | None = None
        self._warned_oversize = False
        self.n_batches = 0
        self.n_graphs = 0

    # -- elementary draws ----------------------------------------------------------
    def sample_instance(self) -> int:
        """The next instance (index into the store): one uniform draw over the alive entries ("iid"), or the next
        entry of the current epoch's permutation ("epoch", a new permutation of the alive entries once it is used
        up)."""
        if self.instance_order == "epoch":
            if self._pos >= self._perm.size:
                alive = self.store.alive_indices()
                if alive.size == 0:
                    raise DataError("every training instance was marked unusable")
                self._perm = alive[self.rng.permutation(alive.size)]
                self._pos = 0
                self.epochs_started += 1
            i = int(self._perm[self._pos])
            self._pos += 1
            return i
        alive = self.store.alive_indices()
        if alive.size == 0:
            raise DataError("every training instance was marked unusable")
        return int(alive[self.rng.integers(alive.size)])

    def sample_member(self, rec: InstanceRecord) -> int:
        """One draw of a pool member of `rec` with its quality weights."""
        return int(self.rng.choice(rec.n_members, p=rec.weights))

    def _draw_record(self) -> tuple[int, InstanceRecord]:
        """Draw instances until one is usable (unusable ones are logged and marked dead)."""
        while True:
            i = self.sample_instance()
            try:
                return i, self.store.get(i)
            except DataError as exc:
                self.log.warning("skipping unusable instance: %s", exc)

    def draw_example(self, rec: InstanceRecord, k: int) -> tuple[np.ndarray, np.ndarray]:
        """The random part of one example: the mask of `rec` at level `k` and its token loss weights."""
        mask = mask_tokens(self.rng, rec.n_tok, int(k), self.schedule)
        lw = token_loss_weights(mask, int(k), self.schedule, self.cfg.diffusion.loss_weighting,
                                self.cfg.diffusion.hybrid_lambda)
        return mask, lw

    def build_example(self, rec: InstanceRecord, member: int, mask: np.ndarray, lw: np.ndarray) -> dict:
        """The graph dict of a drawn example (no randomness)."""
        return _build_graph(rec, member, mask, lw, self.feat_cfg)

    # -- batches ---------------------------------------------------------------------------
    def plan_batch(self) -> BatchPlan:
        """Every random draw of the next capped batch, in the order of the module docstring:
        instances, then the levels, then per graph its member and its mask."""
        ids: list[int] = []
        recs: list[InstanceRecord] = []
        nnz = 0
        while len(ids) < self.max_graphs:
            if self._pending is not None:
                i, self._pending = self._pending, None
                rec = self.store.get(i)
            else:
                i, rec = self._draw_record()
            if ids and nnz + rec.nnz > self.nnz_cap:
                self._pending = i                      # opens the next batch: no draw is ever discarded
                break
            if not ids and rec.nnz > self.nnz_cap and not self._warned_oversize:
                self.log.warning("instance %s has %d nonzeros > batch_nnz_cap=%d; it is trained alone",
                                 rec.entry.name, rec.nnz, self.nnz_cap)
                self._warned_oversize = True
            ids.append(i)
            recs.append(rec)
            nnz += rec.nnz
        B = len(ids)
        levels = sample_levels(self.rng, B, self.schedule.K, bool(self.cfg.diffusion.stratified_levels),
                               law=str(getattr(self.cfg.diffusion, "level_law", "uniform")))
        members = np.zeros(B, dtype=np.int64)
        masks: list[np.ndarray] = []
        lws: list[np.ndarray] = []
        for g, rec in enumerate(recs):
            members[g] = self.sample_member(rec)
            mask, lw = self.draw_example(rec, int(levels[g]))
            masks.append(mask)
            lws.append(lw)
        return BatchPlan(np.asarray(ids, dtype=np.int64), recs, members, levels, masks, lws, nnz)

    def finish_batch(self, plan: BatchPlan, graphs: list[dict]) -> TrainBatch:
        """The :class:`TrainBatch` of `plan` with its built `graphs` (counts the batch)."""
        B = len(plan.records)
        n_tok = np.asarray([rec.n_tok for rec in plan.records], dtype=np.int64).reshape(B)
        n_masked = np.asarray([np.count_nonzero(g["tok_masked"]) for g in graphs], dtype=np.int64).reshape(B)
        self.n_batches += 1
        self.n_graphs += B
        return TrainBatch(graphs, plan.instance_ids, plan.members, plan.levels, n_tok, n_masked, plan.nnz)

    def next_batch(self) -> TrainBatch:
        """The next capped batch (module docstring for the sampling order)."""
        plan = self.plan_batch()
        graphs = [self.build_example(rec, int(plan.members[g]), plan.masks[g], plan.loss_weights[g])
                  for g, rec in enumerate(plan.records)]
        return self.finish_batch(plan, graphs)

    def __iter__(self) -> Iterator[TrainBatch]:
        while True:
            yield self.next_batch()


class BatchPrefetcher:
    """Run a :class:`TrainSampler` in one daemon thread, `depth` batches ahead.

    Order is preserved (a single producer feeds a FIFO queue), so the batch sequence
    is identical to calling ``sampler.next_batch()`` directly.  Exceptions raised in
    the producer are re-raised in the consumer on the next :meth:`next`.  Use as a
    context manager or call :meth:`close`.
    """

    def __init__(self, sampler: TrainSampler, depth: int = 2):
        if depth < 1:
            raise ValueError("depth must be >= 1")
        self.sampler = sampler
        self._q: queue.Queue = queue.Queue(maxsize=int(depth))
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name="cgmd-prefetch", daemon=True)
        self._thread.start()

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                item: object = self.sampler.next_batch()
            except BaseException as exc:      # noqa: BLE001 - forwarded to the consumer
                item = exc
            while not self._stop.is_set():
                try:
                    self._q.put(item, timeout=0.1)
                    break
                except queue.Full:
                    continue
            if isinstance(item, BaseException):
                return

    def next(self) -> TrainBatch:
        """The next batch (blocks until the producer has one)."""
        while True:
            try:
                item = self._q.get(timeout=1.0)
                break
            except queue.Empty:
                if not self._thread.is_alive():
                    raise RuntimeError("prefetch thread died without producing a batch")
        if isinstance(item, BaseException):
            raise item
        return item

    def close(self) -> None:
        self._stop.set()
        while True:                                     # unblock a producer waiting on a full queue
            try:
                self._q.get_nowait()
            except queue.Empty:
                break
        self._thread.join(timeout=5.0)

    def __enter__(self) -> "BatchPrefetcher":
        return self

    def __exit__(self, *exc) -> None:
        self.close()


# ---------------------------------------------------------------------------
# process-parallel graph building
# ---------------------------------------------------------------------------
#: Keys of a training graph dict that are an instance's STATIC arrays (the same objects for every state of
#: the instance, :func:`cgmde.features.build_graph_dict`) -> the `StaticFeatures` attribute holding them. A
#: worker returns ``None`` for them and the parent re-attaches its own record's arrays, so they are never
#: pickled (the edge list is most of a graph's bytes on set cover).
_STATIC_GRAPH_KEYS = {"edge_var": "edge_var", "edge_con": "edge_con", "edge_feat": "edge_feat",
                      "tok_kind": "tok_kind", "cand_tok": "cand_tok", "cand_var": "cand_var",
                      "cand_feat": "cand_feat_static"}

_WORKER: dict = {}


def _worker_init(store: InstanceStore, feat_cfg: FeatureConfig) -> None:
    """Pool initializer (fork start method: the workers inherit the arguments)."""
    _WORKER["store"] = store
    _WORKER["feat_cfg"] = feat_cfg


def _worker_build(task: tuple) -> list:
    """Build one graph in a worker. Returns ``[(key, array or None for a static key), ...]``."""
    i, member, mask, lw = task
    rec = _WORKER["store"].get(int(i))
    g = _build_graph(rec, int(member), mask, lw, _WORKER["feat_cfg"])
    return [(k, None if k in _STATIC_GRAPH_KEYS else v) for k, v in g.items()]


def _attach(rec: InstanceRecord, items: list) -> dict:
    """Inverse of the stripping in :func:`_worker_build`, with the parent's static arrays."""
    st = rec.static
    return {k: (getattr(st, _STATIC_GRAPH_KEYS[k]) if (v is None and k in _STATIC_GRAPH_KEYS) else v)
            for k, v in items}


class ProcessBatchPrefetcher:
    """Build the graphs of a :class:`TrainSampler`'s batches in `workers` forked processes.

    One daemon thread plans batches in the parent (:meth:`TrainSampler.plan_batch`: every
    random draw, in the sequential order) and hands each batch's graph builds to a
    ``multiprocessing`` pool (fork start method), keeping ``depth + 1`` batches in flight.
    Finished batches are delivered in plan order.  The batch sequence therefore equals
    ``sampler.next_batch()`` called directly (graph building is deterministic and consumes
    no randomness), array for array.  :meth:`InstanceStore.prebuild` runs first, in the
    constructor, so the workers share every record copy-on-write. A worker only returns
    the per-state arrays.  The workers never touch torch or CUDA, so forking a parent that
    has initialised CUDA is safe (as for torch's own DataLoader).  Exceptions from the
    planner or a worker are re-raised in the consumer on the next :meth:`next`.  A worker that
    dies (OOM kill, signal) or a batch that is not ready within `stall_timeout` seconds raises
    in the consumer instead of hanging (``multiprocessing.Pool`` replaces a dead worker but
    never completes its lost task).  Use as a context manager or call :meth:`close`.
    """

    def __init__(self, sampler: TrainSampler, workers: int, depth: int = 2, stall_timeout: float = 900.0):
        if int(workers) < 1:
            raise ValueError("workers must be >= 1")
        if depth < 1:
            raise ValueError("depth must be >= 1")
        if not stall_timeout > 0:
            raise ValueError("stall_timeout must be > 0")
        self.stall_timeout = float(stall_timeout)
        self.sampler = sampler
        self.workers = int(workers)
        self.depth = int(depth)
        t0 = time.perf_counter()
        n = sampler.store.prebuild()
        self.prebuild_seconds = time.perf_counter() - t0
        sampler.log.info("process prefetcher: prebuilt %d records in %.1fs; forking %d graph workers",
                         n, self.prebuild_seconds, self.workers)
        self._pool = multiprocessing.get_context("fork").Pool(self.workers, initializer=_worker_init,
                                                              initargs=(sampler.store, sampler.feat_cfg))
        self._pids = self._worker_pids()
        self._q: queue.Queue = queue.Queue(maxsize=self.depth)
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name="cgmd-prefetch-proc", daemon=True)
        self._thread.start()

    def _worker_pids(self) -> frozenset:
        return frozenset(p.pid for p in self._pool._pool)       # the Pool's live worker processes

    def _put(self, item: object) -> None:
        while not self._stop.is_set():
            try:
                self._q.put(item, timeout=0.1)
                return
            except queue.Full:
                continue

    def _run(self) -> None:
        inflight: collections.deque = collections.deque()
        try:
            while not self._stop.is_set():
                while len(inflight) < self.depth + 1:
                    plan = self.sampler.plan_batch()
                    tasks = [(int(i), int(m), mk, lw) for i, m, mk, lw in
                             zip(plan.instance_ids, plan.members, plan.masks, plan.loss_weights)]
                    inflight.append((plan, self._pool.map_async(_worker_build, tasks, chunksize=1)))
                plan, res = inflight.popleft()
                t0 = time.monotonic()
                while not res.ready():
                    if self._stop.is_set():
                        return
                    if self._worker_pids() != self._pids:
                        raise RuntimeError("a graph worker process died (killed or crashed; e.g. out of memory): "
                                           "its batch can never complete")
                    if time.monotonic() - t0 > self.stall_timeout:
                        raise TimeoutError(f"a training batch was not built within {self.stall_timeout:.0f} s "
                                           f"by {self.workers} graph workers")
                    res.wait(0.1)
                items = res.get()
                graphs = [_attach(rec, it) for rec, it in zip(plan.records, items)]
                self._put(self.sampler.finish_batch(plan, graphs))
        except BaseException as exc:      # noqa: BLE001 - forwarded to the consumer
            self._put(exc)

    def next(self) -> TrainBatch:
        """The next batch (blocks until it is built and raises instead of waiting forever)."""
        t0 = time.monotonic()
        while True:
            try:
                item = self._q.get(timeout=1.0)
                break
            except queue.Empty:
                if not self._thread.is_alive():
                    raise RuntimeError("process prefetch thread died without producing a batch")
                if time.monotonic() - t0 > 2 * self.stall_timeout:   # the planner itself is stuck
                    raise TimeoutError(f"no training batch arrived within {2 * self.stall_timeout:.0f} s")
        if isinstance(item, BaseException):
            raise item
        return item

    def close(self) -> None:
        self._stop.set()
        while True:                                     # unblock a producer waiting on a full queue
            try:
                self._q.get_nowait()
            except queue.Empty:
                break
        self._thread.join(timeout=5.0)
        self._pool.terminate()
        self._pool.join()

    def __enter__(self) -> "ProcessBatchPrefetcher":
        return self

    def __exit__(self, *exc) -> None:
        self.close()
