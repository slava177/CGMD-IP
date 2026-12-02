"""Persistent SCIP backend: solution pools, references and the solver steps.

One :class:`SCIPSolver` owns ONE PySCIPOpt model of an :class:`~cgmde.instance.Instance`
that is built once and reused for every :meth:`SCIPSolver.solve` call: the model is
returned to the PROBLEM stage with ``freeTransform()``, the working bounds, the
objective, the objective limit (cutoff), the time limit and an optional warm start
are applied, and SCIP is run again.  Nothing from a previous call leaks into the
next one (``misc/transsolsorig`` is off, so old incumbents are not re-injected as
silent warm starts. Bounds and objective are restored when not requested).

Semantics guaranteed by :meth:`SCIPSolver.solve`:

* ``status == 'infeasible'`` only when SCIP PROVES that the task -- the original rows
  restricted to the given working bounds AND to the cutoff, if one is given -- has no
  solution.  A time / node limit without incumbent is ``'unresolved'`` (never
  relabelled), so is any other undecided SCIP status (``inforunbd``, ``unbounded``
  without incumbent, ...).
* every solution vector returned (``x`` and every ``pool`` member) has been
  re-verified with ``inst.verify`` on the ORIGINAL instance (integer values rounded
  exactly, exact domain membership including gaps, continuous values kept as SCIP
  returned them).  If SCIP's incumbent fails verification the status is ``'error'``
  and ``x`` is ``None`` -- a correctness bug to be investigated, never a statistic
  (the raw vector is then kept as ``x_unverified`` for the trust-region search's
  round-and-reverify fallback. Nothing else reads it).
* ``obj`` and pool objectives are ALWAYS in the ORIGINAL objective ``inst.c``, also
  when ``obj_override`` was used for the solve.
* ``dual_bound`` is a valid lower bound on the ORIGINAL objective over the task as
  posed (working bounds, cutoff): SCIP's ``getDualbound`` with ``+-1e20`` mapped to
  ``+-inf``, ``-inf`` when nothing is available, and ``-inf`` whenever
  ``obj_override`` was used (SCIP's value then bounds a different objective and is kept in
  ``info['dual_bound_override']``).  ``+inf`` means the task was
  proven infeasible.
* the cutoff ``tau`` means "objective <= tau" exactly as ``Instance.verify`` checks it
  (``obj <= tau + 1e-6 * max(1, |tau|)``): SCIP's objective limit is derived from that
  tolerance-inflated value (see :meth:`SCIPSolver._objective_limit` for the integral
  objective case), so a solution with objective exactly ``tau`` is accepted.
  With ``obj_override`` the cutoff applies to the override objective.  A solution that
  SCIP stores although it is worse than the limit is never an incumbent or pool member
  of the task (it is counted in ``info``), so a proven ``'infeasible'`` stays so.
* gapped integer domains (``inst.domains`` such as ``{0, 2}``) are modelled exactly with
  binary indicator columns, so SCIP never returns an out-of-domain value.
* ``trace`` records ``(wall seconds since solve start, SCIP objective)`` each time SCIP's
  best stored solution within the objective limit improves (SCIP's own objective, i.e.
  the override objective when one was given). An accepted full warm start is the first
  entry, and the last entry equals ``info['obj_solve']`` whenever there is an incumbent.

The SCIP model is an implementation detail: only ``inst.n`` original variables are
ever read back, in instance order.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from cgmde.instance import EQ, GE, LE, Instance

#: SCIP's numerical infinity. Bounds at or beyond it are reported as ``+-inf``.
SCIP_INFINITY = 1e20
#: Relative/absolute tolerance used to turn the cutoff ``tau`` into SCIP's objective limit.
#: Identical to ``Instance.verify``'s ``atol`` so both agree on "objective <= tau".
CUTOFF_TOL = 1e-6

EMPHASES = ("default", "aggressive", "fast", "feasibility", "off")
STATUSES = ("optimal", "feasible", "infeasible", "unresolved", "error")


# ---------------------------------------------------------------------------
@dataclass
class SCIPSettings:
    """Static solver settings, applied once when the model is built.

    ``emphasis``: ``default`` leaves SCIP's defaults. ``aggressive`` / ``fast`` / ``off``
    call ``setHeuristics`` with the corresponding ``SCIP_PARAMSETTING`` (``off`` disables
    all primal heuristics). ``feasibility`` calls ``setEmphasis(FEASIBILITY)``.
    ``heuristics_freq`` (e.g. ``-1``) overrides every ``heuristics/<name>/freq`` parameter
    after the emphasis was applied.  ``node_limit`` sets ``limits/nodes`` (``None`` =
    unlimited).  ``threads`` sets ``parallel/maxnthreads`` (SCIP itself is sequential
    unless the concurrent solver is used).  ``seed`` sets both
    ``randomization/randomseedshift`` and ``randomization/permutationseed``.
    ``pool_size`` is ``limits/maxsol`` (number of stored solutions) when a pool is
    collected.  All fields are validated in ``__post_init__``.
    """

    threads: int = 1
    seed: int = 0
    emphasis: str = "default"          # default | aggressive | fast | feasibility | off
    presolve: bool = True
    verbose: bool = False
    node_limit: int | None = None
    heuristics_freq: int | None = None  # e.g. -1 disables every primal heuristic
    pool_size: int = 200

    def __post_init__(self) -> None:
        if self.emphasis not in EMPHASES:
            raise ValueError(f"emphasis must be one of {EMPHASES}, got {self.emphasis!r}")
        if int(self.threads) < 1:
            raise ValueError("threads must be >= 1")
        if int(self.seed) < 0:
            raise ValueError("seed must be >= 0")
        if self.node_limit is not None and int(self.node_limit) < -1:
            raise ValueError("node_limit must be None, -1 (unlimited) or >= 0")
        if int(self.pool_size) < 1:
            raise ValueError("pool_size must be >= 1")
        self.threads, self.seed, self.pool_size = int(self.threads), int(self.seed), int(self.pool_size)
        self.presolve, self.verbose = bool(self.presolve), bool(self.verbose)
        if self.node_limit is not None:
            self.node_limit = int(self.node_limit)
        if self.heuristics_freq is not None:
            self.heuristics_freq = int(self.heuristics_freq)


@dataclass
class SolveResult:
    """Outcome of one :meth:`SCIPSolver.solve` call.

    ``status`` is one of ``optimal | feasible | infeasible | unresolved | error`` (see the
    module docstring for the exact meaning).  ``x`` / ``obj`` are the verified incumbent
    and its ORIGINAL objective (``None`` without incumbent).  ``dual_bound`` is a valid
    lower bound for the task as posed (``-inf`` if none, ``+inf`` if proven infeasible).
    ``wall`` is the wall time of the whole ``solve`` call, ``n_nodes`` SCIP's node count,
    ``scip_status`` SCIP's own status string.  ``pool`` holds verified, deduplicated
    (by integer assignment, best original objective kept) ``(x, obj)`` pairs sorted by
    ascending objective when a pool was requested, else ``[]``.  ``warm_accepted`` is
    ``None`` when no warm start was given, else whether SCIP accepted it (a full warm
    start is accepted iff SCIP's own feasibility check under the working bounds passes
    and its objective is within the cutoff. A partial warm start is "accepted" when it
    was stored as a candidate for SCIP's completion heuristic).  ``trace`` is the list
    of ``(seconds since solve start, SCIP objective)`` of every new incumbent.  ``info``
    holds JSON-friendly bookkeeping (``objective_space``, ``obj_solve``, ``n_sols``,
    ``solving_time``, pool counters, verification details on ``error``).  ``x_unverified``
    is SCIP's stored incumbent exactly as SCIP returned it when it FAILED ``inst.verify``
    (``status == 'error'``, ``x is None``), kept so a caller may apply a fallback to it
    (``cgmde.search.trust_region`` rounds and re-verifies it). ``None`` in every other case.
    """

    status: str
    x: np.ndarray | None
    obj: float | None
    dual_bound: float
    wall: float
    n_nodes: int
    scip_status: str
    pool: list[tuple[np.ndarray, float]] = field(default_factory=list)
    warm_accepted: bool | None = None
    trace: list[tuple[float, float]] = field(default_factory=list)
    info: dict[str, Any] = field(default_factory=dict)
    x_unverified: np.ndarray | None = None

    def __post_init__(self) -> None:
        if self.status not in STATUSES:
            raise ValueError(f"bad status {self.status!r}")


# ---------------------------------------------------------------------------
def _scip_bound(model: Any, v: float) -> float:
    """Map ``+-inf`` to SCIP's infinity."""
    if v == math.inf:
        return model.infinity()
    if v == -math.inf:
        return -model.infinity()
    return float(v)


def _from_scip_bound(v: float) -> float:
    """Map SCIP's ``+-1e20`` (or beyond) to ``+-inf``."""
    v = float(v)
    if math.isnan(v):
        return -math.inf
    if abs(v) >= SCIP_INFINITY:
        return math.copysign(math.inf, v)
    return v


def _make_tracer_class():
    """Build the event-handler class lazily (PySCIPOpt import only when SCIP is used)."""
    from pyscipopt import SCIP_EVENTTYPE, Eventhdlr

    class _IncumbentTracer(Eventhdlr):
        """Records ``(wall since t0, SCIP objective)`` whenever SCIP's best stored solution
        improves and lies within the objective limit.

        SOLFOUND (= BESTSOLFOUND | POORSOLFOUND) is caught because SCIP files a solution
        whose objective equals its internal cutoff bound (e.g. the cutoff of the task on
        an integral objective) as "poor" although it becomes the incumbent. Strict
        improvement filtering removes genuine non-improving solutions.  ``eventinit`` is
        called by SCIP at the start of EVERY solve of the reused model, so the event is
        (re)caught for each :meth:`SCIPSolver.solve` call.
        """

        def __init__(self) -> None:
            super().__init__()
            self.trace: list[tuple[float, float]] = []
            self.t0: float = time.perf_counter()
            self.objlimit: float = math.inf
            self.last: float | None = None

        def reset(self, t0: float, objlimit: float) -> None:
            self.trace, self.t0, self.objlimit, self.last = [], t0, objlimit, None

        def eventinit(self) -> None:
            self.model.catchEvent(SCIP_EVENTTYPE.SOLFOUND, self)

        def eventexit(self) -> None:
            self.model.dropEvent(SCIP_EVENTTYPE.SOLFOUND, self)

        def eventexec(self, event) -> None:  # noqa: ANN001 (PySCIPOpt event object)
            # getPrimalbound() lags behind at this point (observed with SCIP 10). The best
            # solution object is already up to date.
            try:
                sol = self.model.getBestSol()
                obj = float(self.model.getSolObjVal(sol, original=True))
            except Exception:       # never let an exception escape into SCIP's callback
                return
            if obj > self.objlimit:
                return
            if self.last is None or obj < self.last - 1e-9 * max(1.0, abs(self.last)):
                self.last = obj
                self.trace.append((time.perf_counter() - self.t0, obj))

    return _IncumbentTracer


# ---------------------------------------------------------------------------
class SCIPSolver:
    """Persistent SCIP model of one instance. See the module docstring for the guarantees.

    The model is built in ``__init__`` (variables with vtype ``B``/``I``/``C``, bounds,
    objective. One linear row per instance row from csr slices. Indicator columns for
    gapped domains) and reused by every :meth:`solve`.  Call :meth:`close` (or use the
    object as a context manager) to free the SCIP model.
    """

    def __init__(self, inst: Instance, settings: SCIPSettings | None = None):
        from pyscipopt import Model, quicksum

        self.inst = inst
        self.settings = settings if settings is not None else SCIPSettings()
        self.n_solves = 0
        self._closed = False
        s = self.settings
        n = inst.n

        m = Model(str(inst.name) if inst.name else "cgmde")
        if not s.verbose:
            m.hideOutput()
        self._model = m
        self._apply_static_settings()

        # variables ------------------------------------------------------------
        self._vars = []
        for i in range(n):
            lo, hi = float(inst.lb[i]), float(inst.ub[i])
            if inst.is_int[i]:
                vt = "B" if (lo >= 0.0 and hi <= 1.0) else "I"
            else:
                vt = "C"
            self._vars.append(m.addVar(name=f"x{i}", vtype=vt, lb=_scip_bound(m, lo),
                                       ub=_scip_bound(m, hi), obj=float(inst.c[i])))
        self._cur_lb = inst.lb.astype(np.float64).copy()      # bounds currently set in SCIP
        self._cur_ub = inst.ub.astype(np.float64).copy()

        # rows from csr slices --------------------------------------------------
        A = inst.A
        indptr, indices, data = A.indptr, A.indices, A.data
        for r in range(inst.m):
            lo_, hi_ = indptr[r], indptr[r + 1]
            expr = quicksum(float(a) * self._vars[int(j)]
                            for j, a in zip(indices[lo_:hi_].tolist(), data[lo_:hi_].tolist()))
            rhs = float(inst.b[r])
            se = int(inst.sense[r])
            if se == LE:
                m.addCons(expr <= rhs, name=f"r{r}")
            elif se == GE:
                m.addCons(expr >= rhs, name=f"r{r}")
            elif se == EQ:
                m.addCons(expr == rhs, name=f"r{r}")
            else:                                   # pragma: no cover - Instance validates senses
                raise ValueError(f"bad sense {se}")

        # gapped domains: x_i = sum_k d_k lam_k, sum_k lam_k = 1 ------------------
        self._gap: dict[int, tuple[np.ndarray, list]] = {}
        for i, d in enumerate(inst.domains or []):
            if d is None or d.size == int(d.max() - d.min()) + 1:
                continue
            lams = [m.addVar(name=f"lam{i}_{k}", vtype="B", lb=0.0, ub=1.0, obj=0.0) for k in range(d.size)]
            m.addCons(quicksum(lams) == 1.0, name=f"gap_one{i}")
            m.addCons(self._vars[i] - quicksum(float(dk) * lam for dk, lam in zip(d.tolist(), lams)) == 0.0,
                      name=f"gap_link{i}")
            self._gap[i] = (d, lams)

        # incumbent trace --------------------------------------------------------
        self._tracer = _make_tracer_class()()
        m.includeEventhdlr(self._tracer, "cgmd_incumbent_trace",
                           "records (wall, objective) of every new incumbent")
        self._obj_is_override = False

    # -- settings -------------------------------------------------------------
    def _apply_static_settings(self) -> None:
        from pyscipopt import SCIP_PARAMEMPHASIS, SCIP_PARAMSETTING

        m, s = self._model, self.settings
        if s.emphasis == "aggressive":
            m.setHeuristics(SCIP_PARAMSETTING.AGGRESSIVE)
        elif s.emphasis == "fast":
            m.setHeuristics(SCIP_PARAMSETTING.FAST)
        elif s.emphasis == "off":
            m.setHeuristics(SCIP_PARAMSETTING.OFF)
        elif s.emphasis == "feasibility":
            m.setEmphasis(SCIP_PARAMEMPHASIS.FEASIBILITY, quiet=True)
        if not s.presolve:
            m.setPresolve(SCIP_PARAMSETTING.OFF)
        m.setParam("randomization/randomseedshift", int(s.seed))
        m.setParam("randomization/permutationseed", int(s.seed))
        m.setParam("parallel/maxnthreads", int(s.threads))
        m.setParam("limits/nodes", -1 if s.node_limit is None else int(s.node_limit))
        if s.heuristics_freq is not None:
            for key in m.getParams():
                if key.startswith("heuristics/") and key.endswith("/freq"):
                    m.setParam(key, int(s.heuristics_freq))
        # solves must be independent: do not carry incumbents over as silent warm starts
        m.setParam("misc/transsolsorig", False)

    # -- lifecycle -------------------------------------------------------------
    def close(self) -> None:
        """Free the SCIP model. Idempotent. ``solve`` raises ``RuntimeError`` afterwards."""
        if self._closed:
            return
        self._closed = True
        try:
            self._model.freeProb()
        except Exception:
            pass
        self._model = None
        self._vars = []
        self._gap = {}

    def __enter__(self) -> "SCIPSolver":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()

    def __del__(self) -> None:  # pragma: no cover - best effort
        try:
            self.close()
        except Exception:
            pass

    # -- per-solve helpers ---------------------------------------------------------
    def _effective_bounds(self, lb: np.ndarray | None, ub: np.ndarray | None) -> tuple[np.ndarray, np.ndarray]:
        """Working bounds intersected with the original ones (the solver never relaxes).

        Raises ``ValueError`` on shape mismatch, NaN, or an empty box (``lb > ub``)."""
        inst = self.inst
        lo = inst.lb.astype(np.float64).copy() if lb is None else np.asarray(lb, dtype=np.float64).reshape(-1)
        hi = inst.ub.astype(np.float64).copy() if ub is None else np.asarray(ub, dtype=np.float64).reshape(-1)
        if lo.shape != (inst.n,) or hi.shape != (inst.n,):
            raise ValueError(f"lb/ub must have shape ({inst.n},)")
        if np.any(np.isnan(lo)) or np.any(np.isnan(hi)):
            raise ValueError("lb/ub must not contain NaN")
        lo = np.maximum(lo, inst.lb)
        hi = np.minimum(hi, inst.ub)
        if np.any(lo > hi):
            bad = np.nonzero(lo > hi)[0][:10].tolist()
            raise ValueError(f"empty working box (lb > ub) at variables {bad}")
        return lo, hi

    def _apply_bounds(self, lo: np.ndarray, hi: np.ndarray) -> None:
        m = self._model
        for i in np.nonzero(lo != self._cur_lb)[0]:
            m.chgVarLb(self._vars[int(i)], _scip_bound(m, float(lo[i])))
        for i in np.nonzero(hi != self._cur_ub)[0]:
            m.chgVarUb(self._vars[int(i)], _scip_bound(m, float(hi[i])))
        self._cur_lb, self._cur_ub = lo, hi

    def _apply_objective(self, c: np.ndarray | None) -> np.ndarray:
        """Set the solve objective (override or original) and return the vector used."""
        from pyscipopt import quicksum

        m = self._model
        if c is None:
            if self._obj_is_override:
                m.setObjective(quicksum(float(ci) * v for ci, v in zip(self.inst.c.tolist(), self._vars) if ci != 0.0),
                               "minimize", clear=True)
                self._obj_is_override = False
            return self.inst.c.astype(np.float64)
        c = np.asarray(c, dtype=np.float64).reshape(-1)
        if c.shape != (self.inst.n,) or not np.all(np.isfinite(c)):
            raise ValueError(f"obj_override must be a finite vector of shape ({self.inst.n},)")
        m.setObjective(quicksum(float(ci) * v for ci, v in zip(c.tolist(), self._vars) if ci != 0.0),
                       "minimize", clear=True)
        self._obj_is_override = True
        return c

    def _add_warm(self, warm: np.ndarray, lo: np.ndarray, hi: np.ndarray, c_solve: np.ndarray,
                  cutoff: float | None, info: dict[str, Any]) -> tuple[bool, float | None]:
        """Offer `warm` to SCIP.  Returns ``(accepted, objective in the solve objective)``.

        A full vector is accepted iff it is within the cutoff (tolerance as in
        ``Instance.verify``) and SCIP's own check (bounds, integrality, all rows, in the
        original space) passes. Otherwise it is not added at all.  Entries that are NaN
        make it a PARTIAL solution (``createPartialSol``), stored for SCIP's completion
        heuristic. Acceptance then only means "stored".
        """
        m = self._model
        w = np.asarray(warm, dtype=np.float64).reshape(-1)
        if w.shape != (self.inst.n,):
            raise ValueError(f"warm must have shape ({self.inst.n},)")
        known = ~np.isnan(w)
        if not known.all():
            info["warm"] = "partial"
            sol = m.createPartialSol()
            for i in np.nonzero(known)[0]:
                m.setSolVal(sol, self._vars[int(i)], float(w[i]))
                self._set_gap_vals(sol, int(i), float(w[i]))
            accepted = bool(m.addSol(sol, free=True))
            return accepted, None
        info["warm"] = "full"
        if not np.all(np.isfinite(w)):
            info["warm_reason"] = "non_finite"
            return False, None
        obj_w = float(c_solve @ w)
        if cutoff is not None and obj_w > cutoff + CUTOFF_TOL * max(1.0, abs(cutoff)):
            info["warm_reason"] = "above_cutoff"
            return False, obj_w
        sol = m.createSol()
        for i, v in enumerate(self._vars):
            m.setSolVal(sol, v, float(w[i]))
        for i in self._gap:
            self._set_gap_vals(sol, i, float(w[i]))
        ok = bool(m.checkSol(sol, printreason=False, completely=True, checkbounds=True,
                             checkintegrality=True, checklprows=True, original=True))
        if not ok:
            m.freeSol(sol)
            info["warm_reason"] = "scip_check_failed"
            return False, obj_w
        accepted = bool(m.addSol(sol, free=True))
        if not accepted:
            info["warm_reason"] = "scip_addsol_rejected"
        return accepted, obj_w

    def _objective_limit(self, cutoff: float, c: np.ndarray) -> float:
        """SCIP objective limit implementing "objective <= cutoff" with ``Instance.verify``'s
        tolerance ``tol = 1e-6 * max(1, |cutoff|)``.

        For an INTEGRAL solve objective (integer coefficients on integer variables, zero on
        continuous ones) every limit in ``(floor(cutoff + tol), floor(cutoff + tol) + 1)``
        accepts exactly the integer objective values ``<= cutoff + tol``. The midpoint is
        used because SCIP internally rounds the cutoff bound of integral objectives with
        ``ceil(limit - feastol) - 1 + delta`` (also after scaling by the coefficient gcd),
        which would prune solutions with objective exactly ``cutoff`` for a limit only
        ``feastol`` above it.  Otherwise the limit is ``cutoff + tol``.
        """
        tol = CUTOFF_TOL * max(1.0, abs(cutoff))
        is_int = self.inst.is_int
        integral = bool(np.all(c[~is_int] == 0.0) and np.all(np.round(c[is_int]) == c[is_int]))
        if integral:
            return math.floor(cutoff + tol) + 0.5
        return cutoff + tol

    def _set_gap_vals(self, sol: Any, i: int, value: float) -> None:
        if i not in self._gap:
            return
        d, lams = self._gap[i]
        r = int(round(value))
        for dk, lam in zip(d.tolist(), lams):
            self._model.setSolVal(sol, lam, 1.0 if dk == r else 0.0)

    def _sol_vector(self, sol: Any) -> np.ndarray:
        m = self._model
        return np.array([m.getSolVal(sol, v) for v in self._vars], dtype=np.float64)

    def _verify(self, x: np.ndarray, tau: float | None) -> tuple[bool, np.ndarray, dict[str, Any]]:
        """``inst.verify`` on the ORIGINAL instance. Returns ``(ok, x_rounded, info)``."""
        ok, vinfo = self.inst.verify(x, tau=tau)
        xr = np.array(x, dtype=np.float64, copy=True)
        ii = self.inst.int_idx
        xr[ii] = np.round(xr[ii])
        return bool(ok), xr, vinfo

    def _incumbent_diagnostics(self, sol: Any, x_raw: np.ndarray) -> dict[str, Any]:
        """JSON-friendly facts about a SCIP incumbent that FAILED ``inst.verify`` (a correctness
        bug to be investigated, never a statistic): SCIP's own feasibility verdict on the same
        solution (``scip_check``: original space, bounds, integrality and rows), its objective as
        SCIP reports it, the solver stage, the raw vector's non-finite count and its largest
        distance from integrality on the integer variables.  Every lookup is guarded: the
        diagnostics must never turn an ``error`` into an exception."""
        m = self._model
        d: dict[str, Any] = {}
        try:
            d["scip_check"] = bool(m.checkSol(sol, printreason=False, completely=True, checkbounds=True,
                                              checkintegrality=True, checklprows=True, original=True))
        except Exception as e:                                    # pragma: no cover - defensive
            d["scip_check"] = None
            d["scip_check_error"] = type(e).__name__
        try:
            d["scip_objective"] = float(m.getSolObjVal(sol))
        except Exception:                                         # pragma: no cover - defensive
            d["scip_objective"] = None
        try:
            d["scip_stage"] = int(m.getStage())
        except Exception:                                         # pragma: no cover - defensive
            d["scip_stage"] = None
        x = np.asarray(x_raw, dtype=np.float64)
        d["n_non_finite"] = int(np.sum(~np.isfinite(x)))
        ii = self.inst.int_idx
        if ii.size and d["n_non_finite"] == 0:
            d["max_int_deviation"] = float(np.max(np.abs(x[ii] - np.round(x[ii]))))
        else:
            d["max_int_deviation"] = None
        return d

    # -- the solve ------------------------------------------------------------------
    def solve(self, time_limit: float, lb: np.ndarray | None = None, ub: np.ndarray | None = None,
              cutoff: float | None = None, warm: np.ndarray | None = None,
              collect_pool: bool = False, obj_override: np.ndarray | None = None) -> SolveResult:
        """Solve the instance restricted to ``[lb, ub]`` (intersected with the original
        bounds. ``None`` = original bounds) under the optional cutoff, with the optional
        warm start and optional objective override, within ``time_limit`` seconds of
        SCIP time.  See the module docstring for the status / bound / objective
        guarantees.  ``time_limit`` must be a finite number ``>= 0`` (``0`` means "stop
        as soon as SCIP checks its clock", which may still yield trivial incumbents).
        Raises ``ValueError`` for malformed arguments (shape, NaN, empty box) and
        ``RuntimeError`` after :meth:`close`.
        """
        t0 = time.perf_counter()
        if self._closed or self._model is None:
            raise RuntimeError("SCIPSolver is closed")
        tl = float(time_limit)
        if math.isnan(tl) or tl < 0.0 or tl == math.inf:
            raise ValueError("time_limit must be a finite number >= 0")
        if cutoff is not None and (math.isnan(float(cutoff))):
            raise ValueError("cutoff must not be NaN")
        m = self._model
        info: dict[str, Any] = {"cutoff": None if cutoff is None else float(cutoff),
                                "objective_space": "override" if obj_override is not None else "original",
                                "time_limit": tl}

        # -- reset to the PROBLEM stage and configure this call -----------------------
        if m.getStage() != 1:                       # SCIP_STAGE_PROBLEM
            m.freeTransform()
        lo, hi = self._effective_bounds(lb, ub)
        self._apply_bounds(lo, hi)
        c_solve = self._apply_objective(obj_override)
        if cutoff is None or float(cutoff) == math.inf:
            cutoff = None
            objlimit = math.inf
            m.setObjlimit(m.infinity())
            info["objlimit"] = None
        else:
            cutoff = float(cutoff)
            objlimit = self._objective_limit(cutoff, c_solve)
            m.setObjlimit(objlimit)
            info["objlimit"] = objlimit
        m.setParam("limits/time", tl)
        m.setParam("limits/maxsol", int(self.settings.pool_size) if collect_pool else 100)

        self._tracer.reset(t0, objlimit)
        warm_accepted: bool | None = None
        if warm is not None:
            warm_accepted, obj_w = self._add_warm(warm, lo, hi, c_solve, cutoff, info)
            if warm_accepted and obj_w is not None:
                self._tracer.trace.append((time.perf_counter() - t0, float(obj_w)))
                self._tracer.last = float(obj_w)

        # -- run ----------------------------------------------------------------------
        m.optimize()
        self.n_solves += 1
        scip_status = str(m.getStatus())
        n_sols = int(m.getNSols())
        info["n_sols"] = n_sols
        try:
            info["solving_time"] = float(m.getSolvingTime())
        except Exception:
            info["solving_time"] = None
        try:
            n_nodes = int(m.getNNodes())
        except Exception:
            n_nodes = 0
        try:
            db = _from_scip_bound(m.getDualbound())
        except Exception:
            db = -math.inf
        if obj_override is not None:
            info["dual_bound_override"] = db
            dual_bound = -math.inf
        else:
            dual_bound = db
        trace = list(self._tracer.trace)

        # -- incumbent -------------------------------------------------------------------
        # SCIP may keep a stored solution that is WORSE than the objective limit (it is then
        # not an incumbent of the task) -- a verified feasible point above the cutoff must
        # never turn a proven 'infeasible' into 'error' nor count as an incumbent.
        x_out: np.ndarray | None = None
        obj_out: float | None = None
        x_unverified: np.ndarray | None = None
        if n_sols > 0:
            best = m.getBestSol()
            x_raw = self._sol_vector(best)
            ok, xr, vinfo = self._verify(x_raw, None)
            if not ok:
                status = "error"
                info["verify"] = {k: v for k, v in vinfo.items() if isinstance(v, (int, float, str, bool)) or v is None}
                info["verify"]["reason"] = vinfo.get("reason", "unknown")
                info["verify"].update(self._incumbent_diagnostics(best, x_raw))
                x_unverified = x_raw                       # the raw vector, for a caller's fallback
            else:
                obj_solve = float(c_solve @ xr)
                info["obj_solve"] = obj_solve
                meets = obj_solve <= objlimit
                if meets:
                    x_out, obj_out = xr, float(vinfo["objective"])
                    status = "optimal" if scip_status == "optimal" else "feasible"
                else:
                    info["stored_above_cutoff"] = obj_solve
                    if scip_status == "infeasible":
                        status = "infeasible"
                    elif scip_status == "optimal":                 # solver inconsistency: never trust it
                        status = "error"
                        info["verify"] = {"reason": "optimal_above_cutoff", "objective": obj_solve}
                    else:
                        status = "unresolved"
        elif scip_status == "infeasible":
            status = "infeasible"
        else:
            status = "unresolved"

        # -- pool ------------------------------------------------------------------------
        pool: list[tuple[np.ndarray, float]] = []
        if collect_pool and n_sols > 0:
            int_idx = self.inst.int_idx
            best_by_key: dict[bytes, tuple[np.ndarray, float]] = {}
            n_raw = n_fail = n_dup = n_above = 0
            for sol in m.getSols():
                n_raw += 1
                x_raw = self._sol_vector(sol)
                ok, xr, vinfo = self._verify(x_raw, None)
                if not ok:
                    n_fail += 1
                    continue
                if float(c_solve @ xr) > objlimit:
                    n_above += 1                                   # feasible for the instance, above the task's cutoff
                    continue
                key = (xr[int_idx].astype(np.int64).tobytes() if int_idx.size
                       else np.round(xr, 9).tobytes())
                o = float(vinfo["objective"])
                prev = best_by_key.get(key)
                if prev is not None:
                    n_dup += 1
                    if o < prev[1]:
                        best_by_key[key] = (xr, o)
                else:
                    best_by_key[key] = (xr, o)
            pool = sorted(best_by_key.values(), key=lambda t: t[1])
            info.update({"n_pool_raw": n_raw, "n_pool_failed_verify": n_fail, "n_pool_duplicates": n_dup,
                         "n_pool_above_cutoff": n_above})

        return SolveResult(status=status, x=x_out, obj=obj_out, dual_bound=float(dual_bound),
                           wall=time.perf_counter() - t0, n_nodes=n_nodes, scip_status=scip_status,
                           pool=pool, warm_accepted=warm_accepted, trace=trace, info=info,
                           x_unverified=x_unverified)


# ---------------------------------------------------------------------------
def solve_once(inst: Instance, time_limit: float, settings: SCIPSettings | None = None,
               **kw: Any) -> SolveResult:
    """Build a :class:`SCIPSolver`, run one :meth:`SCIPSolver.solve` with ``**kw`` and
    free the model.  Same guarantees as :meth:`SCIPSolver.solve`."""
    solver = SCIPSolver(inst, settings)
    try:
        return solver.solve(time_limit, **kw)
    finally:
        solver.close()
