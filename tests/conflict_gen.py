"""Conflict-constrained assignment instances for the tests.

A test helper: it is the only generator of categorical GROUP tokens, which the propagation,
feature, controller and training tests use.

Problem: classes ``V_1..V_n`` of candidates, a conflict graph
``G = (V, E)`` whose edges join candidates of DIFFERENT classes, positive costs
``c_v``::

    min  sum_v c_v y_v
    s.t. sum_{v in V_i} y_v == 1        for every class i          (EQ row, all-ones)
         y_u + y_v <= 1                 for every {u, v} in E       (LE row)
         y_v in {0, 1}

A feasible point is an independent transversal.  Every class is one categorical
GROUP of the returned :class:`~cgmde.instance.Instance` (``inst.groups``), so the
token abstraction sees one ``GROUP_TOKEN`` per class whose candidates are the
class's variables.  Same-class edges are never generated: the ``sum == 1`` row
already makes the alternatives of a class mutually exclusive.

Regimes, all with a uniform class size ``k``:

``friendly``
    Independently generated (no planting).  Every vertex has conflict degree at
    most ``Delta = floor(dbar * k)`` with ``dbar`` drawn from ``[0.25, 0.4]``.
    Since ``k >= 2 * Delta``, Haxell's theorem guarantees an independent
    transversal, so ``meta['feasible_known'] is True`` with reason ``'haxell'``.
``boundary``
    Degree cap ratio drawn from ``[0.45, 0.55]``, i.e. straddling the ``1/2``
    threshold of the uniform-load certificate.  Because the cap may exceed
    ``k/2`` the theorem no longer applies, so a random transversal is PLANTED
    (the edge sampler never joins two planted vertices) and feasibility is
    known by construction.
``poor``
    Dense: degree cap ratio drawn from ``[0.6, 0.95]``.  A fraction
    ``INFEASIBLE_FRAC`` of the sampled instances are provably infeasible
    controls: after the dense graph is built, two classes are joined by ALL
    ``k * k`` cross edges, so any transversal picks a conflicting pair.  The
    remaining instances are feasible by a planted transversal.

Cost modes: ``neutral`` (i.i.d. uniform), ``adversarial`` (cheap <=> highly
conflicting, so greedy cost-following destroys feasibility), ``aligned``
(cheap <=> weakly conflicting).  All costs are strictly positive.  Planted
candidates receive a small positive markup so the planted transversal is not
automatically the cheapest choice (a nontrivial cost structure).

The planted transversal appears ONLY in ``meta['planted']`` (variable indices,
one per class, or ``None``).  It is evaluation-only and must never be given to
models or controllers.

Determinism: every function here draws exclusively from the ``rng`` / ``seed``
it is handed, so the same arguments yield a bit-identical instance.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import scipy.sparse as sp

from cgmde.instance import EQ, LE, Instance

COST_MODES = ("neutral", "adversarial", "aligned")
REGIMES = ("friendly", "boundary", "poor")
SIZES = ("small", "medium", "large")

#: Documented fraction of provably infeasible controls in the ``poor`` regime.
INFEASIBLE_FRAC = 0.25

#: Regime specification (plain dicts so new regimes can be added without code changes).
#: ``deg_ratio`` is the range of the degree cap ratio ``Delta / k``. ``plant`` says
#: whether a transversal is planted. ``infeasible_frac`` is the proportion of
#: infeasible controls drawn in :func:`sample_conflict`.
REGIME_SPECS: dict[str, dict] = {
    "friendly": {"deg_ratio": (0.25, 0.40), "plant": False, "infeasible_frac": 0.0},
    "boundary": {"deg_ratio": (0.45, 0.55), "plant": True, "infeasible_frac": 0.0},
    "poor": {"deg_ratio": (0.60, 0.95), "plant": True, "infeasible_frac": INFEASIBLE_FRAC},
}

#: Size presets: inclusive ranges for the number of classes and the class size k.
SIZE_SPECS: dict[str, dict] = {
    "small": {"n_classes": (50, 100), "k": (8, 16)},
    "medium": {"n_classes": (100, 200), "k": (16, 32)},
    "large": {"n_classes": (200, 400), "k": (16, 32)},
}


@dataclass(frozen=True)
class ConflictParams:
    """Explicit generator parameters (recorded verbatim in ``meta['params']``).

    ``deg_ratio`` is the degree cap as a fraction of ``k`` (``Delta = max(1, floor(deg_ratio * k))``).
    ``fill`` is the fraction of the total cap ``sum(Delta_v) / 2`` the sampler tries to
    realise as edges. ``plant`` plants a transversal. ``infeasible`` additionally joins
    two random classes by all cross edges (implies a provably infeasible instance and
    drops the planted transversal).
    """

    n_classes: int
    k: int
    deg_ratio: float
    cost_mode: str = "neutral"
    fill: float = 0.85
    plant: bool = False
    infeasible: bool = False

    def __post_init__(self) -> None:
        if self.n_classes < 2 or self.k < 1:
            raise ValueError("need at least 2 classes and k >= 1")
        if self.cost_mode not in COST_MODES:
            raise ValueError(f"cost_mode must be one of {COST_MODES}, got {self.cost_mode!r}")
        if not (0.0 <= self.deg_ratio) or not (0.0 <= self.fill <= 1.0):
            raise ValueError("deg_ratio must be >= 0 and fill in [0, 1]")


# ---------------------------------------------------------------------------
def _sample_capped_edges(rng: np.random.Generator, cls_of: np.ndarray, caps: np.ndarray,
                         target: int, forbid_pair: np.ndarray | None = None,
                         max_rounds: int = 400) -> np.ndarray:
    """Random cross-class edges respecting per-vertex degree caps.

    Guarantees: no same-class edge, no duplicate edge, ``deg[v] <= caps[v]`` for all
    ``v``, no edge between two vertices flagged in ``forbid_pair`` (both flagged),
    and at most ``target`` edges.  Returns an ``(E, 2)`` int64 array with ``u < v``,
    sorted lexicographically.  The number of edges can be below ``target`` when the
    caps make more edges impossible. Callers record the realised count.
    """
    n = cls_of.size
    deg = np.zeros(n, dtype=np.int64)
    seen: set[int] = set()
    edges: list[tuple[int, int]] = []
    for _ in range(max_rounds):
        need = target - len(edges)
        if need <= 0:
            break
        avail = np.nonzero(deg < caps)[0]
        if avail.size < 2:
            break
        batch = max(64, 2 * need)
        u = rng.choice(avail, size=batch)
        v = rng.choice(avail, size=batch)
        ok = cls_of[u] != cls_of[v]
        if forbid_pair is not None:
            ok &= ~(forbid_pair[u] & forbid_pair[v])
        u, v = u[ok], v[ok]
        a, b = np.minimum(u, v), np.maximum(u, v)
        keys = np.unique(a.astype(np.int64) * n + b)   # dedupe within the batch (deterministic order)
        for key in keys.tolist():
            if key in seen:
                continue
            i, j = divmod(key, n)
            if deg[i] >= caps[i] or deg[j] >= caps[j]:
                continue
            seen.add(key)
            edges.append((i, j))
            deg[i] += 1
            deg[j] += 1
            if len(edges) >= target:
                break
    E = np.array(edges, dtype=np.int64).reshape(-1, 2)
    if E.shape[0]:
        E = E[np.lexsort((E[:, 1], E[:, 0]))]
    return E


def _degrees(n: int, E: np.ndarray) -> np.ndarray:
    deg = np.zeros(n, dtype=np.int64)
    if E.shape[0]:
        np.add.at(deg, E[:, 0], 1)
        np.add.at(deg, E[:, 1], 1)
    return deg


def _costs(rng: np.random.Generator, deg: np.ndarray, mode: str) -> np.ndarray:
    """Strictly positive costs (>= 1) in the requested mode, rounded to 4 decimals."""
    n = deg.size
    if mode == "neutral":
        base = rng.uniform(1.0, 10.0, size=n)
    else:
        d = deg / max(1.0, float(deg.max())) if n else deg.astype(float)
        if mode == "adversarial":       # cheap <=> highly conflicting
            base = 1.0 + 9.0 * (1.0 - d) + rng.uniform(0.0, 1.5, size=n)
        elif mode == "aligned":         # cheap <=> weakly conflicting
            base = 1.0 + 9.0 * d + rng.uniform(0.0, 1.5, size=n)
        else:
            raise ValueError(f"unknown cost mode {mode!r}")
    return np.round(base, 4)


def build_conflict_instance(name: str, class_sizes: np.ndarray, edges: np.ndarray,
                            cost: np.ndarray, meta: dict) -> Instance:
    """Assemble the Instance: one all-ones EQ row per class (rows ``0..n_classes-1``)
    followed by one ``y_u + y_v <= 1`` row per edge. Classes become ``groups``.

    Raises ``ValueError`` if an edge joins two candidates of the same class.
    """
    class_sizes = np.asarray(class_sizes, dtype=np.int64)
    offs = np.concatenate([[0], np.cumsum(class_sizes)])
    n = int(offs[-1])
    groups = [np.arange(offs[i], offs[i + 1], dtype=np.int64) for i in range(class_sizes.size)]
    cls_of = np.repeat(np.arange(class_sizes.size), class_sizes)
    E = np.asarray(edges, dtype=np.int64).reshape(-1, 2)
    if E.shape[0] and np.any(cls_of[E[:, 0]] == cls_of[E[:, 1]]):
        raise ValueError("same-class conflict edges are not allowed")
    n_cls, n_e = class_sizes.size, E.shape[0]
    rows = np.concatenate([cls_of, np.repeat(np.arange(n_cls, n_cls + n_e), 2)])
    cols = np.concatenate([np.arange(n), E.ravel()])
    A = sp.csr_matrix((np.ones(rows.size), (rows, cols)), shape=(n_cls + n_e, n))
    sense = np.concatenate([np.full(n_cls, EQ, np.int8), np.full(n_e, LE, np.int8)])
    b = np.ones(n_cls + n_e)
    cost = np.asarray(cost, dtype=float).reshape(n)
    if np.any(cost <= 0):
        raise ValueError("costs must be strictly positive")
    return Instance(name, A, sense, b, cost, np.zeros(n), np.ones(n), np.ones(n, bool),
                    None, groups, meta)


def gen_conflict(rng: np.random.Generator, params: ConflictParams, name: str = "conflict",
                 meta_extra: dict | None = None) -> Instance:
    """Generate one conflict-constrained assignment instance from explicit parameters.

    Guarantees:
      * ``inst.groups`` partition all variables into ``params.n_classes`` classes of
        size ``params.k``. Rows ``0..n_classes-1`` are the all-ones ``EQ`` rows.
      * No same-class edge, no duplicate edge. Unless ``params.infeasible`` every degree
        is ``<= max(1, floor(deg_ratio * k))``.
      * If ``params.plant`` and not ``params.infeasible``: ``meta['planted']`` lists one
        variable per class whose indicator vector has been checked with
        ``Instance.verify`` (raises ``RuntimeError`` otherwise) and
        ``meta['feasible_known'] is True``.
      * If ``params.infeasible``: two classes ``meta['infeasible_construction']['classes']``
        are fully cross-connected, hence no independent transversal exists.
        ``meta['feasible_known'] is False``, ``meta['planted'] is None``.
      * Costs are strictly positive.
    """
    p = params
    n_cls, k = p.n_classes, p.k
    class_sizes = np.full(n_cls, k, dtype=np.int64)
    offs = np.concatenate([[0], np.cumsum(class_sizes)])
    n = int(offs[-1])
    cls_of = np.repeat(np.arange(n_cls), class_sizes)
    cap = max(1, int(np.floor(p.deg_ratio * k)))
    caps = np.full(n, cap, dtype=np.int64)

    planted = None
    forbid = None
    if p.plant and not p.infeasible:
        planted = offs[:-1] + rng.integers(0, k, size=n_cls)
        forbid = np.zeros(n, dtype=bool)
        forbid[planted] = True
    target = int(np.floor(p.fill * caps.sum() / 2))
    E = _sample_capped_edges(rng, cls_of, caps, target, forbid)

    infeasible_construction = None
    if p.infeasible:
        i, j = (int(t) for t in rng.choice(n_cls, size=2, replace=False))
        Vi, Vj = np.arange(offs[i], offs[i + 1]), np.arange(offs[j], offs[j + 1])
        uu, vv = np.meshgrid(Vi, Vj, indexing="ij")
        cross = np.stack([np.minimum(uu.ravel(), vv.ravel()), np.maximum(uu.ravel(), vv.ravel())], 1)
        E = np.unique(np.vstack([E, cross]) if E.shape[0] else cross, axis=0)
        infeasible_construction = {"type": "full_cross_pair", "classes": [i, j],
                                   "n_cross_edges": int(cross.shape[0])}

    deg = _degrees(n, E)
    cost = _costs(rng, deg, p.cost_mode)
    if planted is not None:
        cost[planted] = np.round(cost[planted] + rng.uniform(0.0, 2.0, size=n_cls), 4)

    if planted is not None:
        feasible_known, reason = True, "planted"
    elif p.infeasible:
        feasible_known, reason = False, "infeasible_by_construction"
    elif 2 * int(deg.max() if n else 0) <= k:
        feasible_known, reason = True, "haxell"        # k >= 2 * max degree => IT exists
    else:
        feasible_known, reason = False, "unknown"

    meta = {
        "family": "conflict", "params": asdict(p), "n_classes": n_cls, "k": k,
        "class_sizes": class_sizes.tolist(), "n_vars": n, "n_edges": int(E.shape[0]),
        "deg_cap": cap, "max_deg": int(deg.max()) if n else 0,
        "uniform_load": float(deg.max() / k) if n else 0.0, "cost_mode": p.cost_mode,
        "feasible_known": feasible_known, "feasibility_reason": reason,
        "known_status": "infeasible" if p.infeasible else ("feasible" if feasible_known else "unknown"),
        "planted": None if planted is None else planted.tolist(),
        "infeasible_construction": infeasible_construction,
    }
    meta.update(meta_extra or {})
    inst = build_conflict_instance(name, class_sizes, E, cost, meta)
    if planted is not None:
        x = np.zeros(n)
        x[planted] = 1.0
        ok, info = inst.verify(x)
        if not ok:
            raise RuntimeError(f"planted transversal failed verification: {info.get('reason')}")
        inst.meta["planted_objective"] = float(info["objective"])
    return inst


def sample_conflict(seed: int, regime: str, size: str = "small",
                    cost_mode: str | None = None) -> Instance:
    """Draw one instance of the given ``regime`` and ``size`` from ``seed``.

    Guarantees: deterministic in ``(seed, regime, size, cost_mode)``. The regime's
    degree-ratio range, planting rule and infeasible fraction are those of
    ``REGIME_SPECS`` and the class-count / class-size ranges those of ``SIZE_SPECS``.
    ``cost_mode=None`` draws one of ``COST_MODES`` uniformly.  ``meta`` records
    ``regime, size, seed, n_classes, class_sizes, max_deg, uniform_load, feasible_known,
    planted, infeasible_construction`` (and everything :func:`gen_conflict` records).
    """
    if regime not in REGIME_SPECS:
        raise ValueError(f"regime must be one of {tuple(REGIME_SPECS)}, got {regime!r}")
    if size not in SIZE_SPECS:
        raise ValueError(f"size must be one of {tuple(SIZE_SPECS)}, got {size!r}")
    spec, sz = REGIME_SPECS[regime], SIZE_SPECS[size]
    rng = np.random.default_rng(seed)
    n_classes = int(rng.integers(sz["n_classes"][0], sz["n_classes"][1] + 1))
    k = int(rng.integers(sz["k"][0], sz["k"][1] + 1))
    deg_ratio = float(rng.uniform(*spec["deg_ratio"]))
    cm = str(rng.choice(COST_MODES)) if cost_mode is None else cost_mode
    infeasible = bool(rng.uniform() < spec["infeasible_frac"])
    params = ConflictParams(n_classes=n_classes, k=k, deg_ratio=deg_ratio, cost_mode=cm,
                            plant=bool(spec["plant"]), infeasible=infeasible)
    name = f"conflict_{regime}_{size}_s{seed}"
    return gen_conflict(rng, params, name, {"regime": regime, "size": size, "seed": int(seed)})
