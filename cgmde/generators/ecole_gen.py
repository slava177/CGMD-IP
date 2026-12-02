"""Benchmark instances from the REAL Ecole generators (Ecole 0.8.2, conda-forge, on SCIP 10.0.x).

The generators are those of Gasse et al. (2019) as implemented in Ecole. Every instance IS an Ecole draw:

    model = ecole.instance.<Family>Generator.generate_instance(**params, rng=ecole.RandomGenerator(seed))

so an instance is reproducible from ``(family, preset, seed)`` alone, independent of the order in which instances are
generated or how the work is sharded.

Families and presets (:data:`PRESETS`, with the ``zeng`` sizes of Zeng et al., KDD 2024):

    setcover   SetCoverGenerator: SC(2000) = 1000 rows x 2000 cols, density 0.05, max_coef 100 (preset ``zeng``).
               SC(3000) = 1500 x 3000 (``sc3000``) and SC(4000) = 2000 x 4000 (``sc4000``), the larger test sizes
    auction    CombinatorialAuctionGenerator: 500 items x 1500 bids, every other parameter Ecole's default (``zeng``)
    facility   CapacitatedFacilityLocationGenerator: 100 customers x 50 facilities, ratio 5,
               ``continuous_assignment=False`` (all binary)
    indset     IndependentSetGenerator: Barabasi-Albert graph, 1500 nodes, affinity 4 (``zeng``)

``tiny`` holds small sizes for tests. A preset name enters the seed tag of ``scripts/gen_data.py`` and every
instance name, so the names stay fixed.

Conversion (:func:`from_pyscipopt`): the Ecole model is read through ``as_pyscipopt()`` in SCIP's PROBLEM stage, i.e.
the ORIGINAL problem before any presolve, variables in creation order. The result is the project's
:class:`~cgmde.instance.Instance` in MINIMIZATION form: a maximization objective (auction, indset) is negated, and
``meta['obj_sign']`` (-1 for those, +1 otherwise) maps back: original objective = obj_sign * (c^T x) + obj_offset.
Ranged rows (finite lhs < rhs) would be split into a GE and a LE row (``meta['n_ranged_split']``). Ecole's four
generators emit none. Only linear constraints are accepted.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np
import scipy.sparse as sp

from cgmde.instance import EQ, GE, LE, Instance

FAMILIES = ("setcover", "auction", "facility", "indset")

_GEN_CLASS = {
    "setcover": "SetCoverGenerator",
    "auction": "CombinatorialAuctionGenerator",
    "facility": "CapacitatedFacilityLocationGenerator",
    "indset": "IndependentSetGenerator",
}

PRESETS: dict[str, dict[str, dict[str, Any]]] = {
    "zeng": {
        "setcover": dict(n_rows=1000, n_cols=2000, density=0.05, max_coef=100),
        "auction": dict(n_items=500, n_bids=1500),
        "facility": dict(n_customers=100, n_facilities=50, ratio=5.0, continuous_assignment=False),
        "indset": dict(n_nodes=1500, affinity=4),
    },
    "sc3000": {"setcover": dict(n_rows=1500, n_cols=3000, density=0.05, max_coef=100)},
    "sc4000": {"setcover": dict(n_rows=2000, n_cols=4000, density=0.05, max_coef=100)},
    "tiny": {
        "setcover": dict(n_rows=30, n_cols=60, density=0.1, max_coef=100),
        "auction": dict(n_items=20, n_bids=60),
        "facility": dict(n_customers=8, n_facilities=4, ratio=5.0, continuous_assignment=False),
        "indset": dict(n_nodes=40, affinity=4),
    },
}

# `default`: an alias of `zeng`. The tests pass it with smaller sizes.
PRESETS["default"] = PRESETS["zeng"]

#: SCIP's numerical infinity (row sides at or beyond it are absent).
SCIP_INFINITY = 1e20


def ecole_versions() -> dict[str, str]:
    """Versions of the Ecole / SCIP / PySCIPOpt stack in use (for provenance in every instance's meta).

    ``ecole.__version__`` prints 0.8.1 even in the conda-forge 0.8.2 builds, so the conda package record is read when
    available."""
    import ecole
    import pyscipopt

    out = {"ecole_module": str(getattr(ecole, "__version__", "?")), "pyscipopt": str(pyscipopt.__version__),
           "scip": str(pyscipopt.Model().version())}
    try:
        import glob
        import json
        import os
        import sys
        for f in glob.glob(os.path.join(sys.prefix, "conda-meta", "ecole-*.json")) + \
                glob.glob(os.path.join(sys.prefix, "conda-meta", "libecole-*.json")):
            rec = json.load(open(f))
            out[rec["name"]] = f"{rec['version']}={rec['build']}"
    except Exception:  # pragma: no cover - provenance only
        pass
    return out


def preset_params(family: str, preset: str = "zeng", **overrides: Any) -> dict[str, Any]:
    """Generator keyword arguments for ``(family, preset)`` with `overrides` applied."""
    if family not in FAMILIES:
        raise KeyError(f"unknown family {family!r}; choose from {FAMILIES}")
    if preset not in PRESETS or family not in PRESETS[preset]:
        raise KeyError(f"preset {preset!r} has no {family!r} entry")
    params = dict(PRESETS[preset][family])
    params.update(overrides)
    return params


def generate_model(family: str, seed: int, **params: Any):
    """The raw ``ecole.scip.Model`` of one draw (seeded by its own ``ecole.RandomGenerator(seed)``)."""
    import ecole

    cls = getattr(ecole.instance, _GEN_CLASS[family])
    params = dict(params)
    if isinstance(params.get("graph_type"), str):     # "barabasi_albert" | "erdos_renyi" -> Ecole's enum
        params["graph_type"] = getattr(cls.GraphType, params["graph_type"])
    return cls.generate_instance(**params, rng=ecole.RandomGenerator(int(seed)))


def from_pyscipopt(m: Any, name: str) -> tuple[Instance, dict[str, Any]]:
    """Convert a PySCIPOpt model in the PROBLEM stage (the original problem) to a minimization :class:`Instance`.

    Returns ``(instance, info)`` with ``info`` = ``obj_sense``, ``obj_sign``, ``obj_offset``, ``n_ranged_split``.
    Raises ``ValueError`` for a non-linear constraint or a variable type other than binary / integer / continuous.
    """
    if int(m.getStage()) != 1:
        raise ValueError("model must be in SCIP's PROBLEM stage (the original problem)")
    vars_ = m.getVars()
    n = len(vars_)
    col = {v.name: i for i, v in enumerate(vars_)}
    if len(col) != n:
        raise ValueError("duplicate variable names")
    sense_str = str(m.getObjectiveSense()).lower()
    sign = -1.0 if sense_str.startswith("max") else 1.0
    c = np.array([v.getObj() for v in vars_], dtype=np.float64) * sign
    lb = np.array([v.getLbOriginal() for v in vars_], dtype=np.float64)
    ub = np.array([v.getUbOriginal() for v in vars_], dtype=np.float64)
    lb[lb <= -SCIP_INFINITY] = -math.inf
    ub[ub >= SCIP_INFINITY] = math.inf
    vt = [v.vtype() for v in vars_]
    bad = sorted({t for t in vt if t not in ("BINARY", "INTEGER", "IMPLINT", "CONTINUOUS")})
    if bad:
        raise ValueError(f"unsupported variable types {bad}")
    is_int = np.array([t in ("BINARY", "INTEGER") for t in vt], dtype=bool)

    rows_i, cols_j, vals, sense, rhs = [], [], [], [], []
    n_ranged = 0

    def _row(coefs: dict, s: int, b: float) -> None:
        r = len(sense)
        for vname, a in coefs.items():
            if a != 0.0:
                rows_i.append(r)
                cols_j.append(col[vname])
                vals.append(float(a))
        sense.append(s)
        rhs.append(float(b))

    for cons in m.getConss():
        if cons.getConshdlrName() != "linear":
            raise ValueError(f"constraint {cons.name}: handler {cons.getConshdlrName()!r} is not linear")
        coefs = m.getValsLinear(cons)
        lhs, rhs_ = float(m.getLhs(cons)), float(m.getRhs(cons))
        has_l, has_r = lhs > -SCIP_INFINITY, rhs_ < SCIP_INFINITY
        if has_l and has_r and lhs == rhs_:
            _row(coefs, EQ, rhs_)
        elif has_l and has_r:
            n_ranged += 1
            _row(coefs, GE, lhs)
            _row(coefs, LE, rhs_)
        elif has_r:
            _row(coefs, LE, rhs_)
        elif has_l:
            _row(coefs, GE, lhs)
        # a free row (neither side) carries no constraint and is dropped
    A = sp.csr_matrix((vals, (rows_i, cols_j)), shape=(len(sense), n))
    inst = Instance(name, A, np.asarray(sense, np.int8), np.asarray(rhs), c, lb, ub, is_int)
    info = {"obj_sense": "maximize" if sign < 0 else "minimize", "obj_sign": int(sign),
            "obj_offset": float(m.getObjoffset()), "n_ranged_split": int(n_ranged)}
    return inst, info


def sample(family: str, seed: int, preset: str = "zeng", **overrides: Any) -> Instance:
    """One Ecole draw of `family` at ``(preset, seed)``, as a minimization :class:`Instance`.

    Deterministic in ``(family, preset, seed, overrides)`` for a fixed Ecole build (builds against different SCIP
    versions can draw slightly different independent-set instances for the same seed, so the build is recorded in
    ``meta['versions']``). The instance is named ``f"{family}_{preset}_s{seed}"``.
    """
    params = preset_params(family, preset, **overrides)
    model = generate_model(family, seed, **params)
    pm = model.as_pyscipopt()           # shares the SCIP pointer: `model` must stay alive while `pm` is read
    name = f"{family}_{preset}_s{int(seed)}"
    inst, info = from_pyscipopt(pm, name)
    if family == "auction":
        # Ecole names the item rows c_<item> in item order: real items 0..n_items-1 first, then the bidders' dummy
        # XOR items. A bid's bundle size counts real items only, so record how many leading rows are real items,
        # asserting the order this relies on.
        idx = [int(c.name.rsplit("_", 1)[1]) for c in pm.getConss()]
        n_items = int(params.get("n_items", 100))
        n_real = sum(k < n_items for k in idx)
        if idx[:n_real] != sorted(k for k in idx if k < n_items) or any(k < n_items for k in idx[n_real:]):
            raise ValueError(f"{name}: auction rows are not real items first, then dummy items")
        info["n_real_item_rows"] = int(n_real)
    del pm, model
    inst.meta = {"family": family, "preset": preset, "seed": int(seed), "generator": "ecole",
                 "ecole_class": _GEN_CLASS[family], "parameters": dict(params), **info,
                 "versions": ecole_versions()}
    return inst


def original_objective(inst: Instance, x: np.ndarray) -> float:
    """The objective of `x` in the generator's own sense (e.g. the auction revenue, the independent-set size)."""
    sign = float(inst.meta.get("obj_sign", 1))
    return sign * inst.objective(x) + float(inst.meta.get("obj_offset", 0.0))
