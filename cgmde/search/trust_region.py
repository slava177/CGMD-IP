"""Trust-region search around a chain sample (CGMD-IP + TR).

The region follows Predict-and-Search (Han et al., ICLR 2023). Given a set I0 of binaries predicted 0
and a set I1 of binaries predicted 1, SCIP solves the ORIGINAL problem inside one L1 ball around that
partial prediction:

    sum_{i in I0} x_i + sum_{i in I1} (1 - x_i) <= Delta,

so at most Delta of the predicted values may flip. Here the prediction is centred on a verified chain
sample: I0 holds k0 of the sample's zeros and I1 holds k1 of its ones, ranked by the denoiser's
one-step marginals (`select_centred`). This module needs no network, so it is usable and testable
without torch:

* `TrustRegionParams`: the parameters (counts or fractions, the published presets, the SCIP emphasis,
  the release step and the chain-phase settings). It is a `cgmde.config._Base` but not a field of
  `ExperimentConfig`. Rows hash it separately (`cgmde.eval.run.tr_config_hash`, ``tr-v1-``).
* `binary_mask`, `select_centred`: which variables enter the region (only SCIP binaries, ties broken
  by variable index).
* `TrustRegion` and `TrustRegionSolver`: the region as ONE linear row
  ``sum_{I0} x_i - sum_{I1} x_i <= Delta - |I1|`` added to (and deleted from) a persistent
  `SCIPSolver`. One row adds no columns, and SCIP's check accepts a full warm start inside the region.
* `trust_region_search`: the solver step. The region problem gets all of the remaining time. When it
  is CLOSED early (proved optimal or infeasible) and ``release`` is on, the row is deleted and the
  rest of the budget goes to the unrestricted problem, warm-started with the best solution. The
  region phase's own close time and incumbent are kept in ``stages``.

Soundness: the region row lives only in the SCIP model, never in `Instance`, and every solution is
re-verified on the ORIGINAL instance (`SCIPSolver.solve` and `_verify_take`), so a returned ``x`` is
always feasible for the original problem. A stage whose SCIP incumbent fails that verification is
rounded on its integer columns and verified again (`_round_and_reverify`). The rounded point is the
stage's incumbent when it verifies (``stages[].rounded``), else the stage stays an error and so does
the row. A region phase's ``infeasible`` and its dual bound are statements about the restricted
problem only: they never end the search and never enter `ArmResult.dual_bound` (the scip_status of a
row whose last call was restricted is ``restricted:<status>``).
"""
from __future__ import annotations

import hashlib
import math
import time
from dataclasses import dataclass
from typing import Any

import numpy as np

from ..config import _Base
from ..instance import Instance
from ..solver.scip import EMPHASES, SCIPSettings, SCIPSolver, SolveResult
from .result import ArmResult, _shift_trace, _verify_take

#: Row-format version of the trust-region rows (``realised.tr_version``).
TR_VERSION = 1
#: The evaluation arms parameterised by `TrustRegionParams` (`cgmde.eval.run`).
TR_BASES = ("chain_trust_region",)
#: Han et al. 2023, Appendix G Table 4, PS+SCIP: (k0, k1, Delta) as COUNTS.
PS_PRESETS: dict[str, tuple[int, int, int]] = {"IP": (400, 5, 1), "WA": (0, 500, 5),
                                               "IS": (300, 300, 15), "CA": (400, 0, 10)}
UNITS = ("count", "frac")
CHAIN_MODES = ("samples",)
RANKS = ("marginal",)
#: Source of the marginals the region ranks by: the denoiser's one-step full-mask pass.
MARGINALS = ("denoiser",)
#: A solver call is not started with less than this much time left.
MIN_CALL_S = 0.05
_UNSET = -1.0


def round_count(x: float) -> int:
    """Round a non-negative real count half up, robust to float noise: ``floor(x + 0.5 + 1e-9)``.

    Never ``ceil`` of a product: ``0.07 * 100`` is ``7.000000000000001`` in floating point, and
    ``ceil`` turns it into 8.
    """
    return int(math.floor(float(x) + 0.5 + 1e-9))


@dataclass
class TrustRegionParams(_Base):
    """Parameters of the trust-region search. See the module docstring.

    ``preset`` names a published (k0, k1, Delta) of `PS_PRESETS` and excludes k0 / k1 / delta.
    Otherwise ``k0`` / ``k1`` are counts (``units = "count"``) or fractions of the number of
    binaries (``"frac"``), and ``delta`` is a count or a fraction of ``|I0| + |I1|``. ``-1`` means
    unset. ``emphasis`` is the SCIP heuristics emphasis of the solver step. ``release`` gives the rest
    of the budget to the unrestricted problem once the region problem is closed.

    Chain phase: from-scratch reverse chains run until ``chain_samples`` COMPLETE (verified) samples
    exist. A chain that ends without one does not count. No new chain starts after
    ``chain_share * B`` once a sample exists, and the phase is cut at ``chain_cap * B``.
    ``chain_mode``, ``rank`` and ``marginals`` each have one value here: from-scratch samples, centre
    zeros and ones ranked by the denoiser's full-mask marginals. All fields enter the row hash.
    """

    preset: str = ""
    units: str = "count"
    k0: float = _UNSET
    k1: float = _UNSET
    delta: float = _UNSET
    emphasis: str = "aggressive"
    release: bool = True
    chain_mode: str = "samples"
    chain_samples: int = 1
    chain_share: float = 0.25
    chain_cap: float = 0.5
    rank: str = "marginal"
    marginals: str = "denoiser"

    # -- validation -------------------------------------------------------------------
    def _set(self) -> dict[str, bool]:
        return {k: float(getattr(self, k)) != _UNSET for k in ("k0", "k1", "delta")}

    def validate(self, base: str) -> None:
        """Raise ``ValueError`` unless these parameters are complete and meaningful for `base`.

        Called at CLI time, so a bad setting fails before any work.
        """
        if base not in TR_BASES:
            raise ValueError(f"trust-region parameters belong to one of {TR_BASES}, not {base!r}")
        if self.emphasis not in EMPHASES:
            raise ValueError(f"tr.emphasis must be one of {EMPHASES}, got {self.emphasis!r}")
        for name, allowed in (("units", UNITS), ("chain_mode", CHAIN_MODES), ("rank", RANKS),
                              ("marginals", MARGINALS)):
            if getattr(self, name) not in allowed:
                raise ValueError(f"tr.{name} must be one of {allowed}, got {getattr(self, name)!r}")
        if self.preset and self.preset not in PS_PRESETS:
            raise ValueError(f"tr.preset must be one of {sorted(PS_PRESETS)}, got {self.preset!r}")
        if not (0.0 < float(self.chain_share) <= float(self.chain_cap) <= 1.0):
            raise ValueError("need 0 < tr.chain_share <= tr.chain_cap <= 1, got "
                             f"{self.chain_share} / {self.chain_cap}")
        if int(self.chain_samples) < 1:
            raise ValueError(f"tr.chain_samples must be >= 1, got {self.chain_samples}")
        given = self._set()
        for k in ("k0", "k1", "delta"):
            v = float(getattr(self, k))
            if given[k] and (v < 0 or not math.isfinite(v)):
                raise ValueError(f"tr.{k} must be >= 0 (or -1 = unset), got {v}")
        if self.preset:
            if any(given.values()):
                raise ValueError("tr.preset excludes tr.k0 / tr.k1 / tr.delta (give one or the other)")
            if self.units != "count":
                raise ValueError("tr.preset gives counts: tr.units must be 'count'")
        elif not all(given.values()):
            missing = [k for k, v in given.items() if not v]
            raise ValueError(f"{base} needs a region: give tr.preset=<{'|'.join(sorted(PS_PRESETS))}> "
                             f"or all of tr.k0, tr.k1, tr.delta (missing: {', '.join(missing)})")
        else:
            for k in ("k0", "k1", "delta"):
                v = float(getattr(self, k))
                if self.units == "count" and v != round(v):
                    raise ValueError(f"tr.{k} = {v} is not a whole count (use tr.units=frac for fractions)")
                if self.units == "frac" and v > 1.0:
                    raise ValueError(f"tr.{k} = {v} is a fraction and must lie in [0, 1]")

    # -- realised counts --------------------------------------------------------------
    def requested(self) -> tuple[float, float, float]:
        """(k0, k1, delta) as requested: the preset's counts, or the raw fields."""
        if self.preset:
            k0, k1, d = PS_PRESETS[self.preset]
            return float(k0), float(k1), float(d)
        return float(self.k0), float(self.k1), float(self.delta)

    def raw_counts(self, n_bin: int) -> tuple[int, int]:
        """(k0, k1) as requested counts for `n_bin` eligible binaries, BEFORE any clipping (a
        fraction is rounded by `round_count`. A count may exceed `n_bin`). ``tr_clipped`` compares
        the realised |I0| / |I1| with these."""
        k0r, k1r, _ = self.requested()
        if self.units == "frac":
            return round_count(k0r * n_bin), round_count(k1r * n_bin)
        return int(k0r), int(k1r)

    def counts(self, n_bin: int, clip: bool = True) -> tuple[int, int]:
        """(k0, k1) as counts for `n_bin` eligible binaries.

        ``clip=True``: k1 <= n_bin, then k0 <= n_bin - k1, so I0 and I1 can be disjoint subsets of
        the binaries. ``clip=False`` (the centred selection, where I0 and I1 come from the centre's
        zeros and ones and are clipped to those): only clipped to n_bin each.
        """
        k0, k1 = self.raw_counts(n_bin)
        k0, k1 = min(max(k0, 0), int(n_bin)), min(max(k1, 0), int(n_bin))
        if clip:
            k0 = min(k0, int(n_bin) - k1)
        return k0, k1

    def delta_count(self, n_constrained: int) -> int:
        """The radius Delta as a count: the preset's / the given count, or ``round(delta * |I|)``."""
        _, _, d = self.requested()
        if self.units == "frac" and not self.preset:
            return round_count(d * int(n_constrained))
        return int(d)


# ---------------------------------------------------------------------------
def binary_mask(inst: Instance) -> np.ndarray:
    """(n,) bool: the variables SCIP types as binary ("B": integer with bounds within [0, 1]).

    These, and only these, may enter a trust region. General integers (a domain wider than {0, 1})
    and continuous variables stay free.
    """
    return np.asarray(inst.is_int, bool) & (np.asarray(inst.lb) >= 0.0) & (np.asarray(inst.ub) <= 1.0)


def _check_scores(p1: np.ndarray, idx: np.ndarray) -> np.ndarray:
    p = np.asarray(p1, dtype=np.float64)
    if idx.size and not np.all(np.isfinite(p[idx])):
        raise ValueError("marginals must be finite on every eligible binary")
    return p


def select_centred(x_hat: np.ndarray, p1: np.ndarray | None, elig: np.ndarray, k0: int,
                   k1: int) -> tuple[np.ndarray, np.ndarray]:
    """Region around a complete assignment `x_hat` (the chain's best sample).

    Z = the eligible zeros of `x_hat`, O = its eligible ones. I0 = the `k0` members of Z with the
    SMALLEST p1, I1 = the `k1` members of O with the LARGEST p1 (ties by index). The counts are
    clipped to |Z| and |O|. With ``p1 = None`` the counts must cover Z and O entirely (I0 = Z,
    I1 = O). Returns sorted int64 index arrays.
    """
    el = np.asarray(elig, bool)
    x = np.asarray(x_hat, dtype=np.float64)
    Z = np.flatnonzero(el & (x < 0.5)).astype(np.int64)
    O = np.flatnonzero(el & (x > 0.5)).astype(np.int64)
    k0 = min(max(int(k0), 0), Z.size)
    k1 = min(max(int(k1), 0), O.size)
    if p1 is None:
        if k0 < Z.size or k1 < O.size:
            raise ValueError("a partial centred region needs marginals to rank by")
        return Z, O
    p = _check_scores(p1, np.concatenate([Z, O]))
    I0 = np.sort(Z[np.lexsort((Z, p[Z]))][:k0])
    I1 = np.sort(O[np.lexsort((O, -p[O]))][:k1])
    return I0.astype(np.int64), I1.astype(np.int64)


@dataclass
class TrustRegion:
    """``sum_{I0} x_i + sum_{I1} (1 - x_i) <= delta`` over binaries. Centre 0 on I0, 1 on I1."""

    I0: np.ndarray
    I1: np.ndarray
    delta: int
    n_bin: int

    def __post_init__(self) -> None:
        self.I0 = np.asarray(self.I0, dtype=np.int64)
        self.I1 = np.asarray(self.I1, dtype=np.int64)
        self.delta = int(self.delta)
        if np.intersect1d(self.I0, self.I1).size:
            raise ValueError("I0 and I1 must be disjoint")

    @property
    def n_constrained(self) -> int:
        return int(self.I0.size + self.I1.size)

    @property
    def rhs(self) -> int:
        """Right-hand side of the linear form ``sum_{I0} x_i - sum_{I1} x_i <= delta - |I1|``."""
        return int(self.delta - self.I1.size)

    def distance(self, x: np.ndarray) -> int:
        """Number of flipped predictions of `x` (rounded) over I."""
        xr = np.round(np.asarray(x, dtype=np.float64))
        return int(xr[self.I0].sum() + (1.0 - xr[self.I1]).sum())

    def contains(self, x: np.ndarray) -> bool:
        return self.distance(x) <= self.delta

    @property
    def sel_hash(self) -> str:
        """12 hex characters identifying (I0, I1): makes device-dependent tie breaks visible."""
        return hashlib.sha1(self.I0.tobytes() + b"|" + self.I1.tobytes()).hexdigest()[:12]


class TrustRegionSolver(SCIPSolver):
    """`SCIPSolver` that can carry ONE trust-region row, added and deleted in the PROBLEM stage.

    ``partial_retry`` (on by default): when a FULL warm start fails SCIP's own check and the
    instance has continuous variables, it is offered once more with the continuous entries unknown
    (a partial solution for SCIP's completion heuristic), so a chain vector whose continuous part
    SCIP judges slightly differently is not lost. ``info['warm_retry'] = 'partial'`` records it.
    A pure-integer instance never retries.
    """

    def __init__(self, inst: Instance, settings: SCIPSettings | None = None, partial_retry: bool = True):
        super().__init__(inst, settings)
        self._tr = None
        self.partial_retry = bool(partial_retry)

    def _to_problem_stage(self) -> None:
        if self._model.getStage() != 1:              # SCIP_STAGE_PROBLEM
            self._model.freeTransform()

    def set_trust_region(self, tr: TrustRegion) -> None:
        """Add the region row (replacing a previous one). An empty region adds nothing."""
        from pyscipopt import quicksum

        if self._closed or self._model is None:
            raise RuntimeError("SCIPSolver is closed")
        self.clear_trust_region()
        if tr.n_constrained == 0:
            return
        self._to_problem_stage()
        expr = (quicksum(self._vars[int(i)] for i in tr.I0)
                - quicksum(self._vars[int(i)] for i in tr.I1))
        self._tr = self._model.addCons(expr <= float(tr.rhs), name="cgmd_tr")

    def clear_trust_region(self) -> None:
        """Delete the region row, if any."""
        if self._tr is None or self._model is None:
            self._tr = None
            return
        self._to_problem_stage()
        self._model.delCons(self._tr)
        self._tr = None

    def _add_warm(self, warm, lo, hi, c_solve, cutoff, info):
        accepted, obj_w = super()._add_warm(warm, lo, hi, c_solve, cutoff, info)
        if (accepted or not self.partial_retry or info.get("warm_reason") != "scip_check_failed"
                or self.inst.cont_idx.size == 0):
            return accepted, obj_w
        w = np.asarray(warm, dtype=np.float64).reshape(-1).copy()
        w[self.inst.cont_idx] = np.nan
        info["warm_retry"] = "partial"
        info["warm_reason_full"] = info.pop("warm_reason")
        accepted, _ = super()._add_warm(w, lo, hi, c_solve, cutoff, info)
        return accepted, None


def _round_and_reverify(inst: Instance, res: SolveResult
                        ) -> tuple[np.ndarray | None, float | None, dict[str, Any] | None]:
    """Fallback for a stage whose SCIP incumbent FAILED `inst.verify`.

    A typical cause is a time-limited stage whose incumbent sits slightly off integrality, beyond the
    verifier's tolerance, while SCIP's own check accepts it. The raw incumbent
    (`SolveResult.x_unverified`) is rounded on the integer columns and re-verified on the ORIGINAL
    instance. Returns ``(x, objective, record)``: the objective recomputed by `inst.verify` (never
    SCIP's value) and the solver's verification facts about the UNROUNDED incumbent with its
    ``max_int_deviation``. Returns ``(None, None, None)`` when there is nothing to round or the
    rounded point fails too (the stage then stays an error). Only called on
    ``res.status == "error"``.
    """
    if res.x_unverified is None:
        return None, None, None
    x = np.array(res.x_unverified, dtype=np.float64).reshape(-1)
    if x.shape != (inst.n,) or not np.all(np.isfinite(x)):
        return None, None, None
    ii = inst.int_idx
    dev = float(np.max(np.abs(x[ii] - np.round(x[ii])))) if ii.size else 0.0
    x[ii] = np.round(x[ii])
    ok, vinfo = inst.verify(x)
    if not ok:
        return None, None, None
    record = dict(res.info.get("verify") or {})
    record["max_int_deviation"] = dev
    return x, float(vinfo["objective"]), record


# ---------------------------------------------------------------------------
def trust_region_search(inst: Instance, budget_s: float, seed: int, *, tr: TrustRegion | None,
                        warm: np.ndarray | None, emphasis: str = "aggressive", release: bool = True,
                        t_offset: float = 0.0, arm_name: str = "trust_region") -> ArmResult:
    """The solver step: SCIP on the region (or unrestricted) with all the remaining time.

    `budget_s` is what is LEFT of the search's budget. `t_offset` is the time the caller already
    spent (marginals, chain phase) and is added to every trace time, so the trace is on the search's
    clock. The `SCIPSolver` build is inside this clock and every call's time limit is computed after
    it. No cutoff is passed: a cutoff equal to the chain's objective would reject that very warm
    start and blur ``infeasible``.

    With a region: phase ``tr`` gets all the remaining time, warm-started with `warm` (the centre).
    If it is closed (``optimal`` / ``infeasible``) with time to spare and `release` is on, the row is
    deleted and phase ``unconstrained`` gets the rest, warm-started with the best solution so far.
    Without a region: one phase, ``warm`` when a warm start is given, else ``unconstrained``.

    ``info['realised']`` carries ``stages`` (one dict per SCIP call), ``incumbent_phase``,
    ``t_build``, ``tr_closed``, ``warm_accepted`` / ``warm_reason`` (first call) and the version /
    emphasis / release. ``info['scip_status']`` is the last call's status, prefixed
    ``restricted:`` when that call carried the region. The dual bound comes from unrestricted calls
    only (``-inf`` otherwise). A stage whose SCIP incumbent failed `inst.verify` but whose ROUNDED
    incumbent verifies (`_round_and_reverify`) carries ``rounded: True`` and ``rounding`` (the
    solver's facts about the unrounded point, ``max_int_deviation`` among them) with the status a
    verified incumbent gets. One whose rounded point fails too stays ``status == "error"`` with the
    solver's ``verify`` facts, and the row is an error row.
    """
    t0 = time.perf_counter()
    solver = TrustRegionSolver(inst, SCIPSettings(seed=int(seed), emphasis=emphasis))
    trace: list[tuple[float, float]] = []
    stages: list[dict[str, Any]] = []
    st: dict[str, Any] = {"best_x": None, "best_obj": None, "phase": None, "dual": -np.inf,
                          "solver_s": 0.0, "last": None}

    def run(phase: str, warm_vec: np.ndarray | None):
        left = budget_s - (time.perf_counter() - t0)          # computed AFTER the build
        if left <= MIN_CALL_S:
            return None
        offset = float(t_offset) + time.perf_counter() - t0
        res = solver.solve(left, warm=warm_vec)
        st["solver_s"] += res.wall
        if phase != "tr":                                     # only an unrestricted solve bounds the original
            st["dual"] = max(st["dual"], res.dual_bound)
        x, obj = _verify_take(inst, res)
        rounding = None
        if res.status == "error":
            # the raw incumbent rounded on its integer columns and re-verified on the original rows is
            # the stage's incumbent when it verifies. Otherwise (None, None, None) and the stage stays an error
            x, obj, rounding = _round_and_reverify(inst, res)
        improved = False
        if x is not None:
            for t, o in _shift_trace(res, offset, inst):
                if st["best_obj"] is None or o < st["best_obj"] - 1e-12:
                    trace.append((t, o))
            if st["best_obj"] is None or obj < st["best_obj"] - 1e-12:
                st["best_x"], st["best_obj"], st["phase"], improved = x, obj, phase, True
        stage = {"phase": phase, "time_limit": float(left), "wall": float(res.wall),
                 "status": res.status, "scip_status": res.scip_status, "objective": obj,
                 "improved": improved, "warm_accepted": res.warm_accepted,
                 "warm_reason": res.info.get("warm_reason"),
                 "warm_retry": res.info.get("warm_retry"), "n_nodes": int(res.n_nodes),
                 "tr_distance": (None if (x is None or tr is None) else tr.distance(x))}
        if rounding is not None:
            # the rounded point is the stage's incumbent: it gets the status a verified incumbent gets
            # from `SCIPSolver.solve`, and the record says it was rounded
            stage["status"] = "optimal" if res.scip_status == "optimal" else "feasible"
            stage["rounded"] = True
            stage["rounding"] = rounding
        elif res.status == "error":
            # SCIP's stored incumbent failed `inst.verify`: keep the solver's verification facts so the
            # row can be investigated
            stage["verify"] = dict(res.info.get("verify") or {})
            stage["n_sols"] = res.info.get("n_sols")
        stages.append(stage)
        st["last"] = (phase, res)
        return res

    closed = False
    # an empty region (k0 = k1 = 0) restricts nothing: run it as the unrestricted problem
    region = tr if (tr is not None and tr.n_constrained > 0) else None
    try:
        if region is not None:
            solver.set_trust_region(region)
        t_build = time.perf_counter() - t0
        if region is not None:
            r = run("tr", warm)
            # the stage's recorded status (== r.status unless the stage's incumbent was rounded)
            closed = r is not None and stages[-1]["status"] in ("optimal", "infeasible")
            if release and closed:
                solver.clear_trust_region()
                run("unconstrained", st["best_x"])
        else:
            run("warm" if warm is not None else "unconstrained", warm)
    finally:
        solver.close()
    last_phase, last_res = st["last"] if st["last"] is not None else (None, None)
    if last_res is None:
        scip_status = None
    elif last_phase == "tr":
        scip_status = f"restricted:{last_res.scip_status}"
    else:
        scip_status = last_res.scip_status
    first = stages[0] if stages else {}
    # the region phase on its own (its wall is the close time when it was closed early)
    reg = next((s for s in stages if s["phase"] == "tr"), None)
    region_phase = {"tr_phase_status": None if reg is None else reg["status"],
                    "tr_phase_objective": None if reg is None else reg["objective"],
                    "tr_phase_seconds": None if reg is None else reg["wall"]}
    realised = {"tr_version": TR_VERSION, "tr_emphasis": emphasis, "tr_release": bool(release),
                **region_phase, "stages": stages, "incumbent_phase": st["phase"], "t_build": float(t_build),
                "solver_seconds": float(st["solver_s"]), "n_solver_calls": len(stages),
                "tr_closed": bool(closed) if region is not None else None,
                "tr_dist_final": (None if (tr is None or st["best_x"] is None)
                                  else tr.distance(st["best_x"])),
                "warm_accepted": first.get("warm_accepted"), "warm_reason": first.get("warm_reason"),
                "warm_retry": first.get("warm_retry")}
    info: dict[str, Any] = {"scip_status": scip_status, "realised": realised}
    status = "found" if st["best_x"] is not None else "none"
    errored = [s for s in stages if s["status"] == "error"]
    if errored:
        # A solver stage whose incumbent failed verification (and whose rounded incumbent failed it
        # too) is a bug to investigate: the row is an ERROR row carrying the phase and the verify
        # reason, even when another stage found a verified incumbent (which stays in `x` /
        # `objective` / the trace for the record).
        e = errored[0]
        v = e.get("verify") or {}
        status = "error"
        info["reason"] = (f"solver_incumbent_failed_verification:{e['phase']}:{v.get('reason', 'unknown')}"
                          f":scip_check={v.get('scip_check')}")
        info["verify"] = v
    return ArmResult(arm=arm_name, x=st["best_x"], objective=st["best_obj"], trace=sorted(trace),
                     wall=time.perf_counter() - t0, status=status,
                     solver_seconds=float(st["solver_s"]), dual_bound=float(st["dual"]), info=info)


def fell_back_after_infeasible_region(realised: dict[str, Any]) -> bool:
    """True when the region problem was PROVED infeasible and the unrestricted problem then ran
    (the release step): the result comes from plain SCIP."""
    return (realised.get("tr_phase_status") == "infeasible"
            and any(s.get("phase") == "unconstrained" for s in realised.get("stages") or ()))


def region_fields(params: TrustRegionParams, tr: TrustRegion, inst: Instance, k_counts: tuple[int, int]
                  ) -> dict[str, Any]:
    """Row fields describing the requested and the realised region (all prefixed ``tr_``).

    `k_counts` are the requested (k0, k1) counts BEFORE any clipping
    (`TrustRegionParams.raw_counts`). ``tr_clipped`` says whether |I0| or |I1| came out smaller,
    because the binaries or the centre's zeros / ones clipped it.
    """
    k0r, k1r, dr = params.requested()
    return {"tr_preset": params.preset or None, "tr_units": params.units,
            "tr_k0_req": k0r, "tr_k1_req": k1r, "tr_delta_req": dr,
            "tr_k0": int(tr.I0.size), "tr_k1": int(tr.I1.size), "tr_delta": int(tr.delta),
            "tr_n_constrained": tr.n_constrained, "tr_rhs": tr.rhs, "tr_sel_hash": tr.sel_hash,
            "tr_clipped": bool(tr.I0.size < k_counts[0] or tr.I1.size < k_counts[1])}


def variable_type_fields(inst: Instance) -> dict[str, int]:
    """``tr_n_bin`` / ``tr_n_general_int`` / ``tr_n_cont``: who may enter a region, who never does."""
    el = binary_mask(inst)
    is_int = np.asarray(inst.is_int, bool)
    return {"tr_n_bin": int(el.sum()), "tr_n_general_int": int((is_int & ~el).sum()),
            "tr_n_cont": int((~is_int).sum())}
