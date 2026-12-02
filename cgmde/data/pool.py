"""Feasible solution pools and the quality-weighted training distribution.

A :class:`SolutionPool` holds, for ONE instance, a set of full solution vectors
that have each been verified feasible with :meth:`cgmde.instance.Instance.verify`
on the ORIGINAL instance, together with the recorded objective of every member,
where the member came from (``source``), the solver's reference status / bound
and the solver effort spent.  Pools are the only training signal of the
denoiser, so everything here is deliberately conservative:

* Every candidate is re-verified before it enters a pool (a solver's word is
  never trusted).
* Members are deduplicated by their INTEGER assignment, keeping the best
  recorded objective per distinct assignment (the best verified recourse found
  for each).
* The pool is diversified greedily (max-min Hamming distance over the integer
  variables) starting from the best member, so the best solution is always kept.
* Objective values are stored so that :func:`quality_weights` can build the
  explicit empirical training distribution.

On disk a pool is a ``<name>.pool.npz`` file (see :meth:`SolutionPool.save`).
"""
from __future__ import annotations

import dataclasses
import json
import math
import os
import tempfile
from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np

from cgmde.instance import Instance, _json_default
from cgmde.utils.budget import Budget

POOL_FORMAT_VERSION = 1

#: SCIP's numerical infinity. Solver bounds at or beyond it are stored as ``+/- inf``.
SCIP_INFINITY = 1e20


# ---------------------------------------------------------------------------
def pool_dtype(inst: Instance) -> np.dtype:
    """Storage dtype for solution vectors of `inst`: ``int8`` for pure binary
    instances (all variables integer with ``0 <= lb`` and ``ub <= 1``), ``float32``
    otherwise (general integers or continuous recourse)."""
    if inst.is_pure_ip and bool(np.all(inst.lb >= 0) and np.all(inst.ub <= 1)):
        return np.dtype(np.int8)
    return np.dtype(np.float32)


@dataclass
class SolutionPool:
    """Verified feasible solutions of one instance with their objectives.

    Invariants (checked in ``__post_init__``): ``X`` is 2-D with ``P`` rows,
    ``objs`` has shape ``(P,)`` and is float64, ``source`` has ``P`` strings
    (vocabulary: ``pool``, ``perturb``, ``seed``, ``planted``, ``given``, the indexed kinds as
    ``<kind>:<k>``).
    ``P == 0`` is allowed (e.g. a proven infeasible instance) and then ``X`` has
    shape ``(0, n)``.  Rows are not required to be sorted, but every pool produced
    by :func:`harvest_pool` or the converter is sorted by ascending objective.

    ``ref_status`` is the solver status of the reference solve
    (``optimal | feasible | infeasible | unresolved | error | unknown``), ``ref_obj``
    the best verified objective known for the instance (``None`` if none),
    ``dual_bound`` a valid lower bound on the optimal objective (``-inf`` if none)
    and ``effort_s`` the solver wall time spent to build the pool.  ``meta`` holds
    harvest/conversion bookkeeping (JSON-serialisable).
    """

    X: np.ndarray
    objs: np.ndarray
    source: list[str]
    ref_status: str = "unknown"
    ref_obj: float | None = None
    dual_bound: float = -math.inf
    effort_s: float = 0.0
    meta: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        X = np.asarray(self.X)
        if X.ndim == 1:
            X = X.reshape(1, -1) if X.size else X.reshape(0, 0)
        if X.ndim != 2:
            raise ValueError(f"X must be 2-D, got shape {X.shape}")
        self.X = X
        self.objs = np.asarray(self.objs, dtype=np.float64).reshape(-1)
        if self.objs.shape[0] != X.shape[0]:
            raise ValueError(f"objs has {self.objs.shape[0]} entries for {X.shape[0]} solutions")
        self.source = [str(s) for s in self.source]
        if len(self.source) != X.shape[0]:
            raise ValueError(f"source has {len(self.source)} entries for {X.shape[0]} solutions")
        self.ref_status = str(self.ref_status)
        self.ref_obj = None if self.ref_obj is None else float(self.ref_obj)
        self.dual_bound = -math.inf if self.dual_bound is None else float(self.dual_bound)
        self.effort_s = float(self.effort_s)
        self.meta = dict(self.meta or {})

    # -- views --------------------------------------------------------------
    def __len__(self) -> int:
        return int(self.X.shape[0])

    @property
    def n_vars(self) -> int:
        return int(self.X.shape[1])

    def best_index(self) -> int:
        """Index of the member with the smallest objective (ties -> smallest index)."""
        if len(self) == 0:
            raise ValueError("empty pool")
        return int(np.lexsort((np.arange(len(self)), self.objs))[0])

    def best(self) -> tuple[np.ndarray, float]:
        """``(x, objective)`` of the best member as float64 / float."""
        i = self.best_index()
        return self.X[i].astype(np.float64), float(self.objs[i])

    def subset(self, idx: np.ndarray | list[int]) -> "SolutionPool":
        """A new pool with the members `idx` (in that order). Scalar fields and meta are copied."""
        idx = np.asarray(idx, dtype=np.int64).reshape(-1)
        return SolutionPool(self.X[idx], self.objs[idx], [self.source[int(i)] for i in idx],
                            self.ref_status, self.ref_obj, self.dual_bound, self.effort_s,
                            json.loads(json.dumps(self.meta, default=_json_default)))

    def verify_against(self, inst: Instance, atol: float = 1e-6, rtol: float = 1e-9,
                       obj_atol: float = 1e-6) -> np.ndarray:
        """Per-member ``True`` iff ``inst.verify`` passes AND the recorded objective
        matches the recomputed one within ``obj_atol * max(1, |obj|)``.  Guarantee:
        this is an independent check, it never trusts ``objs``."""
        ok = np.zeros(len(self), dtype=bool)
        for i in range(len(self)):
            good, info = inst.verify(self.X[i].astype(np.float64), atol=atol, rtol=rtol)
            if good:
                obj = float(info["objective"])
                ok[i] = abs(obj - self.objs[i]) <= obj_atol * max(1.0, abs(obj))
        return ok

    # -- io -----------------------------------------------------------------
    def save(self, path: str | os.PathLike) -> None:
        """Write ``<path>`` (conventionally ``<name>.pool.npz``) atomically.

        Contents: ``X``, ``objs`` (float64), ``source`` (fixed-width unicode
        array) and ``header`` (a JSON string with ``format_version, ref_status,
        ref_obj, dual_bound, effort_s, meta``).  No pickling is used, so the file
        loads with ``allow_pickle=False``.  The file is written to a temporary
        sibling and renamed into place, so readers never observe a partial file.
        """
        path = os.fspath(path)
        header = {"format_version": POOL_FORMAT_VERSION, "ref_status": self.ref_status,
                  "ref_obj": self.ref_obj, "dual_bound": self.dual_bound, "effort_s": self.effort_s,
                  "meta": self.meta}
        source = np.asarray(self.source, dtype=str) if self.source else np.zeros(0, dtype="<U1")
        d = os.path.dirname(path) or "."
        os.makedirs(d, exist_ok=True)
        fd, tmp = tempfile.mkstemp(prefix=".tmp-", suffix=".npz", dir=d)
        try:
            with os.fdopen(fd, "wb") as fh:
                np.savez_compressed(fh, X=self.X, objs=self.objs, source=source,
                                    header=np.array(json.dumps(header, default=_json_default)))
            os.replace(tmp, path)
        except BaseException:
            if os.path.exists(tmp):
                os.unlink(tmp)
            raise

    @classmethod
    def load(cls, path: str | os.PathLike) -> "SolutionPool":
        """Inverse of :meth:`save` (``allow_pickle=False``)."""
        z = np.load(os.fspath(path), allow_pickle=False)
        header = json.loads(str(z["header"]))
        return cls(z["X"], z["objs"], [str(s) for s in z["source"].tolist()],
                   header.get("ref_status", "unknown"), header.get("ref_obj"),
                   header.get("dual_bound", -math.inf), header.get("effort_s", 0.0),
                   header.get("meta", {}))


# ---------------------------------------------------------------------------
def quality_weights(objs: np.ndarray, rho: float = 0.2, beta: float = 2.0) -> np.ndarray:
    """The training distribution over the members of one pool.

    With ``F`` the recorded objectives, ``F_min = min F`` and the scale
    ``s = max(1, median |F - F_min|)``::

        w_z = rho / P + (1 - rho) * exp(-beta (F_z - F_min) / s) / sum_u exp(-beta (F_u - F_min) / s)

    Guarantees: the result has shape ``(P,)``, is non-negative, finite and sums to
    1 (renormalised after the mixture to absorb rounding). ``rho = 1`` or
    ``beta = 0`` give the uniform distribution. Equal objectives give the uniform
    distribution. Arbitrarily large objective ranges never produce NaN or inf (the
    softmax is evaluated relative to the minimum, so the best member always has
    unnormalised weight 1).  ``P = 0`` returns an empty array.  Raises
    ``ValueError`` for ``rho`` outside ``[0, 1]``, negative ``beta`` or non-finite
    objectives.
    """
    F = np.asarray(objs, dtype=np.float64).reshape(-1)
    if not (0.0 <= rho <= 1.0):
        raise ValueError(f"rho must be in [0, 1], got {rho}")
    if not (beta >= 0.0):
        raise ValueError(f"beta must be >= 0, got {beta}")
    P = F.shape[0]
    if P == 0:
        return np.zeros(0, dtype=np.float64)
    if not np.all(np.isfinite(F)):
        raise ValueError("objectives must be finite")
    d = F - F.min()                                   # >= 0, exactly 0 at the best member
    s = max(1.0, float(np.median(d)))
    logits = -float(beta) * d / s                     # <= 0, max exactly 0
    soft = np.exp(logits)
    soft /= soft.sum()
    w = rho / P + (1.0 - rho) * soft
    return w / w.sum()


# ---------------------------------------------------------------------------
def integer_keys(X: np.ndarray, int_idx: np.ndarray | None = None) -> np.ndarray:
    """``(P, k)`` int64 array of the rounded integer assignment of every row of
    `X` (over the columns `int_idx`, default all)."""
    X = np.asarray(X)
    X = X.reshape(1, -1) if X.ndim == 1 else X
    cols = X if int_idx is None else X[:, np.asarray(int_idx, dtype=np.int64)]
    return np.round(cols.astype(np.float64)).astype(np.int64)


def dedup_by_integer_assignment(X: np.ndarray, objs: np.ndarray,
                                int_idx: np.ndarray | None = None) -> np.ndarray:
    """Indices of the members to keep after deduplicating by INTEGER assignment.

    Guarantees: exactly one index per distinct rounded integer assignment. For
    each assignment the kept index has the smallest objective (ties broken by the
    smallest original index). The returned indices are ordered by ascending
    objective (ties by original index).  Continuous columns are ignored for the
    key but travel with the kept row (best recourse per assignment).
    """
    objs = np.asarray(objs, dtype=np.float64).reshape(-1)
    P = objs.shape[0]
    if P == 0:
        return np.zeros(0, dtype=np.int64)
    keys = integer_keys(X, int_idx)
    if keys.shape[0] != P:
        raise ValueError("X and objs disagree on the number of members")
    _, inverse = np.unique(keys, axis=0, return_inverse=True)
    inverse = np.asarray(inverse).reshape(-1)
    order = np.lexsort((np.arange(P), objs, inverse))     # by group, then objective, then index
    first = np.ones(P, dtype=bool)
    first[1:] = inverse[order][1:] != inverse[order][:-1]
    kept = order[first]
    return kept[np.lexsort((kept, objs[kept]))]


def select_diverse(X: np.ndarray, objs: np.ndarray, n_target: int,
                   int_idx: np.ndarray | None = None) -> np.ndarray:
    """Greedy max-min Hamming selection of at most `n_target` members.

    The best member (smallest objective, ties by index) is selected first. Each
    further step adds the member maximising the minimum Hamming distance (over the
    columns `int_idx`, default all, after rounding) to the already selected set,
    ties broken by smaller objective then smaller index.  Selection stops early
    when every remaining member has distance 0 to the selected set (i.e. is a
    duplicate integer assignment), so no duplicates are ever selected, even when
    ``n_target >= P``.  Returns the selected indices in selection order (the
    best first). Callers wanting objective order sort afterwards.
    """
    objs = np.asarray(objs, dtype=np.float64).reshape(-1)
    P = objs.shape[0]
    if n_target < 0:
        raise ValueError("n_target must be >= 0")
    if P == 0 or n_target == 0:
        return np.zeros(0, dtype=np.int64)
    keys = integer_keys(X, int_idx)
    best = int(np.lexsort((np.arange(P), objs))[0])
    selected = [best]
    min_dist = (keys != keys[best]).sum(axis=1).astype(np.int64)
    min_dist[best] = -1
    while len(selected) < n_target:
        m = int(min_dist.max())
        if m <= 0:
            break
        cands = np.nonzero(min_dist == m)[0]
        j = int(cands[np.lexsort((cands, objs[cands]))[0]])
        selected.append(j)
        min_dist = np.minimum(min_dist, (keys != keys[j]).sum(axis=1))
        min_dist[j] = -1
    return np.asarray(selected, dtype=np.int64)


# ---------------------------------------------------------------------------
def _settings_with_seed(settings: Any, seed: int) -> Any:
    """Copy of a settings object with its ``seed`` replaced (dataclass or plain object)."""
    if dataclasses.is_dataclass(settings):
        return dataclasses.replace(settings, seed=int(seed))
    import copy
    s = copy.copy(settings)
    s.seed = int(seed)
    return s


def _settings_dict(settings: Any) -> dict:
    if dataclasses.is_dataclass(settings):
        return dataclasses.asdict(settings)
    return dict(getattr(settings, "__dict__", {}))


def perturbed_objective(c: np.ndarray, rng: np.random.Generator, frac: float) -> np.ndarray:
    """Randomised objective for a diversification re-solve.

    Every nonzero coefficient is scaled by ``1 + frac * u`` with ``u ~ U(-1, 1)``
    (sign preserving when ``frac < 1``). Zero coefficients receive additive noise
    ``frac * s * u`` with ``s`` the median absolute nonzero coefficient (1 if all
    coefficients are zero), so feasibility-only instances also get a random
    direction.  Draws exactly ``2 n`` uniforms from `rng`.
    """
    c = np.asarray(c, dtype=np.float64)
    n = c.shape[0]
    u1 = rng.uniform(-1.0, 1.0, size=n)
    u2 = rng.uniform(-1.0, 1.0, size=n)
    nz = c != 0
    s = float(np.median(np.abs(c[nz]))) if nz.any() else 1.0
    out = c * (1.0 + frac * u1)
    out[~nz] = frac * s * u2[~nz]
    return out


def _candidates_of(res: Any) -> list[np.ndarray]:
    """Solution vectors offered by a SolveResult: its pool plus its incumbent."""
    xs: list[np.ndarray] = []
    for item in (getattr(res, "pool", None) or []):
        x = item[0] if isinstance(item, (tuple, list)) else item
        xs.append(np.asarray(x, dtype=np.float64))
    x = getattr(res, "x", None)
    if x is not None:
        xs.append(np.asarray(x, dtype=np.float64))
    return xs


def harvest_pool(inst: Instance, n_target: int, time_limit: float, rng: np.random.Generator,
                 settings: Any | None = None, perturb_rounds: int = 4, perturb_frac: float = 0.3,
                 extra_seeds: int = 2, quality_tol: float | None = None, *,
                 main_frac: float = 0.5, min_solve_s: float = 0.05,
                 solver_factory: Callable[[Instance, Any], Any] | None = None) -> SolutionPool:
    """Collect a diverse pool of verified feasible solutions of `inst` with SCIP.

    Procedure: (1) a MAIN solve on the original objective with
    SCIP's solution pool enabled. (2) ``perturb_rounds`` re-solves with a
    randomised objective (:func:`perturbed_objective`, drawn from `rng`), each
    warm-started from the best verified solution so far. (3) ``extra_seeds``
    re-solves of the original objective with ``settings.seed + k``.  Every
    candidate from every solve is re-verified with ``inst.verify`` on the ORIGINAL
    instance and its objective recomputed there (never taken from a solver).
    Failures are dropped and counted in ``meta['n_failed_verify']``.  Candidates
    are deduplicated by integer assignment keeping the best objective per
    assignment, optionally filtered to
    ``obj <= F_min + quality_tol * max(1, |F_min|)``, then greedily diversified
    (:func:`select_diverse`, always keeping the best) to at most `n_target`
    members.  The returned pool is sorted by ascending objective.

    Time: `time_limit` is the TOTAL solver budget for this instance, accounted
    as the sum of the solver-reported ``wall`` of the solves (model construction
    is not charged, so the split does not depend on build speed).  The main solve
    gets ``main_frac * time_limit`` (all of it when there are no secondary
    solves). The remaining budget, including time the main solve did not use, is
    shared evenly among the secondary solves in order. A secondary solve is
    skipped (recorded in ``meta['solves']``) when less than `min_solve_s`
    remains.  ``effort_s`` is the sum of the solver walls. ``meta['wall_total']``
    the end-to-end wall of the call.

    Reference fields: ``ref_status`` is the main solve's status. ``ref_obj`` the
    best verified objective over all candidates (``None`` if there is none).
    ``dual_bound`` the largest valid lower bound reported by the main and
    extra-seed solves (perturbed solves are never used for bounds).  A main solve
    that proves infeasibility returns an empty pool without secondary solves.

    `settings` is a ``cgmde.solver.scip.SCIPSettings`` (default constructed lazily
    so that importing this module never requires SCIP).  `solver_factory`
    (``(inst, settings) -> solver`` with the ``SCIPSolver`` interface) exists for
    tests and for alternative backends. By default ``SCIPSolver`` is used.
    Solvers are always closed.  Nothing derived from ``inst.meta`` (e.g. a planted
    solution) is ever added to the pool.
    """
    if n_target < 0:
        raise ValueError("n_target must be >= 0")
    if perturb_rounds < 0 or extra_seeds < 0:
        raise ValueError("perturb_rounds and extra_seeds must be >= 0")
    if not (0.0 < main_frac <= 1.0):
        raise ValueError("main_frac must be in (0, 1]")
    if not isinstance(rng, np.random.Generator):
        raise TypeError("rng must be a numpy.random.Generator")

    if solver_factory is None or settings is None:
        from cgmde.solver.scip import SCIPSettings, SCIPSolver   # lazy: SCIP only needed here
        if settings is None:
            settings = SCIPSettings()
        if solver_factory is None:
            solver_factory = SCIPSolver

    int_idx = inst.int_idx
    n_secondary = int(perturb_rounds) + int(extra_seeds)
    budget = Budget(float(time_limit))                   # end-to-end wall only (meta['wall_total'])
    tl_main = float(time_limit) if n_secondary == 0 else main_frac * float(time_limit)

    cand_x: list[np.ndarray] = []
    cand_src: list[str] = []
    solves: list[dict[str, Any]] = []
    effort = 0.0
    dual_bound = -math.inf
    ref_status = "error"

    def _absorb(res: Any, src: str, kind: str, use_bound: bool) -> None:
        nonlocal effort, dual_bound
        xs = _candidates_of(res)
        cand_x.extend(xs)
        cand_src.extend([src] * len(xs))
        effort += float(getattr(res, "wall", 0.0) or 0.0)
        if use_bound:
            db = getattr(res, "dual_bound", None)
            if db is not None and not math.isnan(float(db)):      # -inf harmless, +inf = proven infeasible
                db = float(db)
                if abs(db) >= SCIP_INFINITY:                      # SCIP's numerical infinity
                    db = math.copysign(math.inf, db)
                dual_bound = max(dual_bound, db)
        solves.append({"kind": kind, "status": str(getattr(res, "status", "?")),
                       "wall": float(getattr(res, "wall", 0.0) or 0.0), "n_candidates": len(xs),
                       "time_limit": None})

    def _left() -> float:
        return max(0.0, float(time_limit) - effort)

    def _best_verified() -> np.ndarray | None:
        best, best_obj = None, math.inf
        for x in cand_x:
            ok, info = inst.verify(x)
            if ok and info["objective"] < best_obj:
                best, best_obj = x, info["objective"]
        return best

    # (1) main solve -------------------------------------------------------
    solver = solver_factory(inst, settings)
    try:
        res = solver.solve(time_limit=tl_main, collect_pool=True)
        ref_status = str(getattr(res, "status", "error"))
        _absorb(res, "pool", "main", use_bound=True)
        solves[-1]["time_limit"] = tl_main
        infeasible = ref_status == "infeasible"

        # (2) perturbed objectives ------------------------------------------
        done = 0
        if not infeasible:
            for k in range(1, int(perturb_rounds) + 1):
                c_k = perturbed_objective(inst.c, rng, float(perturb_frac))   # draw even if skipped: reproducible
                tl = _left() / max(1, n_secondary - done)
                done += 1
                if tl < min_solve_s:
                    solves.append({"kind": f"perturb:{k}", "status": "skipped", "wall": 0.0,
                                   "n_candidates": 0, "time_limit": tl})
                    continue
                warm = _best_verified()
                res = solver.solve(time_limit=tl, collect_pool=True, obj_override=c_k, warm=warm)
                _absorb(res, f"perturb:{k}", f"perturb:{k}", use_bound=False)
                solves[-1]["time_limit"] = tl
    finally:
        solver.close()

    # (3) extra seeds -----------------------------------------------------------
    if not infeasible:
        for k in range(1, int(extra_seeds) + 1):
            tl = _left() / max(1, n_secondary - done)
            done += 1
            if tl < min_solve_s:
                solves.append({"kind": f"seed:{k}", "status": "skipped", "wall": 0.0,
                               "n_candidates": 0, "time_limit": tl})
                continue
            s_k = _settings_with_seed(settings, int(getattr(settings, "seed", 0)) + k)
            solver = solver_factory(inst, s_k)
            try:
                res = solver.solve(time_limit=tl, collect_pool=True)
            finally:
                solver.close()
            _absorb(res, f"seed:{k}", f"seed:{k}", use_bound=True)
            solves[-1]["time_limit"] = tl

    # verification on the ORIGINAL instance ---------------------------------------
    ver_x: list[np.ndarray] = []
    ver_obj: list[float] = []
    ver_src: list[str] = []
    n_failed = 0
    for x, src in zip(cand_x, cand_src):
        ok, info = inst.verify(x)
        if not ok:
            n_failed += 1
            continue
        xr = x.copy()
        xr[int_idx] = np.round(xr[int_idx])
        ver_x.append(xr)
        ver_obj.append(float(info["objective"]))
        ver_src.append(src)

    dtype = pool_dtype(inst)
    n_cand = len(cand_x)
    if not ver_x:
        X = np.zeros((0, inst.n), dtype=dtype)
        objs = np.zeros(0, dtype=np.float64)
        src_out: list[str] = []
        n_unique = n_quality = 0
    else:
        Xv = np.stack(ver_x)
        objv = np.asarray(ver_obj, dtype=np.float64)
        keep = dedup_by_integer_assignment(Xv, objv, int_idx)
        n_unique = int(keep.size)
        if quality_tol is not None:
            fmin = float(objv[keep].min())
            keep = keep[objv[keep] <= fmin + float(quality_tol) * max(1.0, abs(fmin))]
        n_quality = int(keep.size)
        sel = keep[select_diverse(Xv[keep], objv[keep], int(n_target), int_idx)]
        sel = sel[np.lexsort((sel, objv[sel]))]                  # ascending objective
        X = Xv[sel].astype(dtype)
        objs = objv[sel]
        src_out = [ver_src[int(i)] for i in sel]

    ref_obj = float(objs.min()) if objs.size else None
    per_source: dict[str, int] = {}
    for s in src_out:
        per_source[s] = per_source.get(s, 0) + 1
    meta = {"harvest": {"n_target": int(n_target), "time_limit": float(time_limit),
                        "perturb_rounds": int(perturb_rounds), "perturb_frac": float(perturb_frac),
                        "extra_seeds": int(extra_seeds), "quality_tol": quality_tol,
                        "main_frac": float(main_frac), "min_solve_s": float(min_solve_s)},
            "settings": _settings_dict(settings), "solves": solves,
            "n_candidates": int(n_cand), "n_failed_verify": int(n_failed),
            "n_verified": int(len(ver_x)), "n_unique": n_unique, "n_after_quality": n_quality,
            "n_selected": int(objs.size), "per_source": per_source, "dtype": str(dtype),
            "wall_total": budget.spent()}
    return SolutionPool(X, objs, src_out, ref_status, ref_obj, dual_bound, effort, meta)
