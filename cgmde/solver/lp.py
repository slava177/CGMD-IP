"""Warm-started LP relaxation checks of residual tasks.

:class:`ResidualLP` keeps ONE LP of an :class:`~cgmde.instance.Instance` with all rows,
integrality relaxed, and re-solves it for arbitrary working bounds.  The preferred
backend is ``pyscipopt.LP`` (SoPlex, bounds changed in place with ``chgBound`` so the
previous basis is reused). With ``backend='auto'`` (every caller's default) the fallback
``scipy.optimize.linprog(method='highs')`` (cold solves) is taken only when building the
SoPlex LP raises, once, at construction (``fallback_reason``). A solve is never retried on
the other backend.  The backend in use is ``ResidualLP.backend`` and is copied into the
``Evidence.info['backend']`` of every :meth:`ResidualLP.check`. No result row persists it.

Outcomes of :meth:`ResidualLP.check` (all scoped by the working bounds and the cutoff):

* ``PRUNE`` / ``lp_infeasible``: the relaxation has no point.  Exact
  (``tolerance_based=False``) when an integer variable's working domain is empty.
  Otherwise tolerance based, and with SoPlex only after the Farkas ray returned by the
  solver has been RE-VERIFIED here (``info['certified']``). An infeasible status without
  a verifiable certificate is ``UNKNOWN`` (ambiguous numerics give UNKNOWN).
* ``PRUNE`` / ``lp_bound_above_cutoff``: a VALID lower bound exceeds ``tau`` (tolerance
  ``1e-6 * max(1, |tau|)``, the same as ``Instance.verify``).  The bound is the Lagrangian
  dual bound recomputed from the solver's multipliers (weak duality holds for ANY
  multiplier vector, see :func:`lagrangian_bound`). The primal LP value is used only when
  that bound is not finite, and a primal objective is never reported as a bound unless
  the solver proved optimality.
* ``PASS`` / ``lp_integral_witness``: the LP optimum is integral on all integer variables
  (tolerance 1e-6), every rounded value lies exactly in its ORIGINAL domain (gaps
  included) and within the working bounds, and ``inst.verify(x, tau)`` passes on the
  original instance with the continuous part taken from the LP.  The verified vector is
  the ``witness``.
* ``UNKNOWN`` otherwise (fractional optimum, out-of-domain integral value, witness
  failing verification, unbounded relaxation, time limit / unclear status), carrying
  the valid ``bound`` when one exists and the LP point in ``info['x']``.

``ResidualLP.x`` / ``duals`` / ``redcost`` / ``bound`` hold the last LP point (for
guidance features), the row multipliers (sign convention of the SCIP LP interface for
minimisation: ``>= 0`` on an active left-hand side, ``<= 0`` on an active right-hand
side), the reduced costs if the backend provides them, and the last valid lower bound.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np
import scipy.sparse as sp

from cgmde.instance import EQ, GE, LE, Instance
from cgmde.status import PASS, PRUNE, UNKNOWN, Evidence

INTEGRALITY_TOL = 1e-6
CUTOFF_TOL = 1e-6           # relative/absolute, identical to Instance.verify
FARKAS_TOL = 1e-6           # relative margin required from a re-verified infeasibility certificate

BACKENDS = ("auto", "soplex", "highs")


# ---------------------------------------------------------------------------
def row_sides(inst: Instance) -> tuple[np.ndarray, np.ndarray]:
    """``(lhs, rhs)`` of every row as ``lhs <= A x <= rhs`` with ``+-inf`` for one-sided rows."""
    lhs = np.where(inst.sense == LE, -np.inf, inst.b).astype(np.float64)
    rhs = np.where(inst.sense == GE, np.inf, inst.b).astype(np.float64)
    return lhs, rhs


def lagrangian_bound(A: sp.csr_matrix, lhs: np.ndarray, rhs: np.ndarray, lb: np.ndarray, ub: np.ndarray,
                     c: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """Valid lower bound on ``min c^T x`` over ``{lhs <= A x <= rhs, lb <= x <= ub}`` for
    ANY multiplier vector ``y`` (weak duality)::

        bound(y) = sum_j (y_j > 0 ? y_j lhs_j : y_j < 0 ? y_j rhs_j : 0)
                 + sum_i (d_i > 0 ? d_i lb_i : d_i < 0 ? d_i ub_i : 0),    d = c - A^T y

    Guarantees: for every feasible ``x``, ``c^T x >= bound(y)`` (exactly, in real
    arithmetic). The result is ``-inf`` when an infinite side/bound meets a nonzero
    multiplier (then the bound is useless but still valid).  With ``c = 0`` a value
    ``> 0`` is a Farkas certificate of infeasibility.  Returns ``(bound, magnitude)``
    where ``magnitude`` is the sum of the absolute values of all finite terms, for
    tolerance scaling.  Zero multipliers never combine with infinite data (no NaN).
    """
    y = np.asarray(y, dtype=np.float64).reshape(-1)
    d = np.asarray(c, dtype=np.float64) - np.asarray(A.T @ y).ravel()
    side = np.zeros(y.shape[0], dtype=np.float64)
    pos, neg = y > 0, y < 0
    side[pos] = y[pos] * lhs[pos]
    side[neg] = y[neg] * rhs[neg]
    box = np.zeros(d.shape[0], dtype=np.float64)
    dp, dn = d > 0, d < 0
    box[dp] = d[dp] * lb[dp]
    box[dn] = d[dn] * ub[dn]
    terms = np.concatenate([side, box])
    finite = np.isfinite(terms)
    magnitude = float(np.abs(terms[finite]).sum())
    if not finite.all():
        if np.any(terms == np.inf) and not np.any(terms == -np.inf):
            return math.inf, magnitude          # e.g. y_j > 0 on lhs = +inf cannot happen. Defensive
        return -math.inf, magnitude
    return float(terms.sum()), magnitude


# ---------------------------------------------------------------------------
class _LPOutcome:
    """Raw backend result: ``status`` in ``optimal | infeasible | unbounded | limit``."""

    __slots__ = ("status", "x", "obj", "y", "redcost", "ray", "iterations")

    def __init__(self, status: str, x: np.ndarray | None = None, obj: float | None = None,
                 y: np.ndarray | None = None, redcost: np.ndarray | None = None,
                 ray: np.ndarray | None = None, iterations: int | None = None):
        self.status, self.x, self.obj, self.y, self.redcost, self.ray, self.iterations = (
            status, x, obj, y, redcost, ray, iterations)


class _SoplexBackend:
    """``pyscipopt.LP`` (SoPlex) with in-place bound changes -> warm-started re-solves."""

    name = "soplex"

    def __init__(self, inst: Instance):
        from pyscipopt import LP, SCIP_LPPARAM

        self._param = SCIP_LPPARAM
        self.lp = LP(str(inst.name) if inst.name else "residual", "minimize")
        self.inf = float(self.lp.infinity())
        n, m = inst.n, inst.m
        lbs = [self._b(v) for v in inst.lb.tolist()]
        ubs = [self._b(v) for v in inst.ub.tolist()]
        self.lp.addCols([[] for _ in range(n)], objs=inst.c.astype(np.float64).tolist(), lbs=lbs, ubs=ubs)
        if m:
            A = inst.A
            rows = [list(zip(A.indices[A.indptr[r]:A.indptr[r + 1]].tolist(),
                             A.data[A.indptr[r]:A.indptr[r + 1]].tolist())) for r in range(m)]
            lhs, rhs = row_sides(inst)
            self.lp.addRows(rows, lhss=[self._b(v) for v in lhs.tolist()], rhss=[self._b(v) for v in rhs.tolist()])
        if self.lp.ncols() != n or self.lp.nrows() != m:          # pragma: no cover - API sanity
            raise RuntimeError("pyscipopt.LP did not build the expected dimensions")
        self._cur_lb = inst.lb.astype(np.float64).copy()
        self._cur_ub = inst.ub.astype(np.float64).copy()
        self.n, self.m = n, m

    def _b(self, v: float) -> float:
        if v == math.inf:
            return self.inf
        if v == -math.inf:
            return -self.inf
        return float(v)

    def solve(self, lb: np.ndarray, ub: np.ndarray, time_limit: float) -> _LPOutcome:
        lp = self.lp
        changed = np.nonzero((lb != self._cur_lb) | (ub != self._cur_ub))[0]
        for i in changed.tolist():
            lp.chgBound(i, self._b(float(lb[i])), self._b(float(ub[i])))
        self._cur_lb, self._cur_ub = lb.copy(), ub.copy()
        lp.setRealParam(self._param.LPTILIM, float(time_limit))
        lp.solve()
        try:
            iters = int(lp.getNIterations())
        except Exception:
            iters = None
        if lp.isOptimal():
            x = np.asarray(lp.getPrimal(), dtype=np.float64)
            y = np.asarray(lp.getDual(), dtype=np.float64) if self.m else np.zeros(0)
            try:
                rc = np.asarray(lp.getRedcost(), dtype=np.float64)
            except Exception:
                rc = None
            return _LPOutcome("optimal", x, float(lp.getObjVal()), y, rc, None, iters)
        ray = None
        try:
            r = lp.getDualRay()
            ray = None if r is None else np.asarray(r, dtype=np.float64)
        except Exception:
            ray = None
        if ray is not None:
            return _LPOutcome("infeasible", ray=ray, iterations=iters)
        try:
            pr = lp.getPrimalRay()
        except Exception:
            pr = None
        if pr is not None:
            return _LPOutcome("unbounded", iterations=iters)
        return _LPOutcome("limit", iterations=iters)


class _HighsBackend:
    """``scipy.optimize.linprog(method='highs')`` cold solves (fallback)."""

    name = "highs"

    def __init__(self, inst: Instance):
        from scipy.optimize import linprog  # noqa: F401  (import check)

        self.inst = inst
        self.n, self.m = inst.n, inst.m
        self.le = np.nonzero(inst.sense == LE)[0]
        self.ge = np.nonzero(inst.sense == GE)[0]
        self.eq = np.nonzero(inst.sense == EQ)[0]
        A = inst.A.tocsr()
        ub_rows = [A[self.le], -A[self.ge]]
        self.A_ub = sp.vstack(ub_rows, format="csr") if (self.le.size + self.ge.size) else None
        self.b_ub = np.concatenate([inst.b[self.le], -inst.b[self.ge]]) if self.A_ub is not None else None
        self.A_eq = A[self.eq] if self.eq.size else None
        self.b_eq = inst.b[self.eq] if self.eq.size else None

    def solve(self, lb: np.ndarray, ub: np.ndarray, time_limit: float) -> _LPOutcome:
        from scipy.optimize import linprog

        bounds = [(None if l == -math.inf else float(l), None if u == math.inf else float(u))
                  for l, u in zip(lb.tolist(), ub.tolist())]
        res = linprog(self.inst.c, A_ub=self.A_ub, b_ub=self.b_ub, A_eq=self.A_eq, b_eq=self.b_eq,
                      bounds=bounds, method="highs", options={"time_limit": float(time_limit)})
        iters = int(getattr(res, "nit", 0) or 0)
        if res.status == 0:
            y = np.zeros(self.m)
            if self.A_ub is not None:
                marg = np.asarray(res.ineqlin.marginals, dtype=np.float64)
                y[self.le] = marg[:self.le.size]
                y[self.ge] = -marg[self.le.size:]
            if self.A_eq is not None:
                y[self.eq] = np.asarray(res.eqlin.marginals, dtype=np.float64)
            rc = None
            try:
                rc = np.asarray(res.lower.marginals, dtype=np.float64) + np.asarray(res.upper.marginals, dtype=np.float64)
            except Exception:
                rc = None
            return _LPOutcome("optimal", np.asarray(res.x, dtype=np.float64), float(res.fun), y, rc, None, iters)
        if res.status == 2:
            return _LPOutcome("infeasible", iterations=iters)
        if res.status == 3:
            return _LPOutcome("unbounded", iterations=iters)
        return _LPOutcome("limit", iterations=iters)


# ---------------------------------------------------------------------------
class ResidualLP:
    """LP relaxation of one instance, re-solved for arbitrary working bounds.

    ``backend`` is ``'auto'`` (SoPlex, falling back to HiGHS if ``pyscipopt.LP`` cannot
    be built), ``'soplex'`` or ``'highs'``.  Attributes after a :meth:`check`: ``x``
    (last LP point, hull bounds), ``duals``, ``redcost`` (``None`` if unavailable),
    ``bound`` (last valid lower bound, ``None`` if none), ``last_status`` (raw backend
    status), ``n_solves``.
    """

    def __init__(self, inst: Instance, backend: str = "auto"):
        if backend not in BACKENDS:
            raise ValueError(f"backend must be one of {BACKENDS}")
        self.inst = inst
        self.lhs, self.rhs = row_sides(inst)
        self.x: np.ndarray | None = None
        self.duals: np.ndarray | None = None
        self.redcost: np.ndarray | None = None
        self.bound: float | None = None
        self.last_status: str | None = None
        self.n_solves = 0
        self.fallback_reason: str | None = None
        if backend in ("auto", "soplex"):
            try:
                self._backend: Any = _SoplexBackend(inst)
            except Exception as e:           # ImportError, AttributeError, RuntimeError ...
                if backend == "soplex":
                    raise
                self.fallback_reason = f"{type(e).__name__}: {e}"
                self._backend = _HighsBackend(inst)
        else:
            self._backend = _HighsBackend(inst)
        self.backend: str = self._backend.name
        # variables with an explicit gapped domain (need exact membership checks)
        self._gapped = [i for i, d in enumerate(inst.domains or [])
                        if d is not None and d.size != int(d.max() - d.min()) + 1]

    # -- bounds ---------------------------------------------------------------------
    def hull_bounds(self, lb: np.ndarray, ub: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Convex hull of the working domains.

        Working bounds are intersected with the original bounds. Integer variables are
        tightened to ``[ceil(lb), floor(ub)]`` (to the smallest / largest domain value
        inside the interval for explicit domains).  Returns ``(hull_lb, hull_ub, empty)``
        where ``empty[i]`` marks a variable with NO admissible value (exact statement).
        Raises ``ValueError`` on shape mismatch or NaN.
        """
        inst = self.inst
        lo = np.asarray(lb, dtype=np.float64).reshape(-1)
        hi = np.asarray(ub, dtype=np.float64).reshape(-1)
        if lo.shape != (inst.n,) or hi.shape != (inst.n,):
            raise ValueError(f"lb/ub must have shape ({inst.n},)")
        if np.any(np.isnan(lo)) or np.any(np.isnan(hi)):
            raise ValueError("lb/ub must not contain NaN")
        lo = np.maximum(lo, inst.lb)
        hi = np.minimum(hi, inst.ub)
        ii = inst.int_idx
        if ii.size:
            lo[ii] = np.ceil(lo[ii] - 1e-9)
            hi[ii] = np.floor(hi[ii] + 1e-9)
        for i in self._gapped:
            d = inst.domains[i]
            inside = d[(d >= lo[i] - 1e-9) & (d <= hi[i] + 1e-9)]
            if inside.size:
                lo[i], hi[i] = float(inside.min()), float(inside.max())
            else:
                lo[i], hi[i] = 1.0, 0.0                    # marks emptiness below
        empty = lo > hi
        return lo, hi, empty

    # -- the check --------------------------------------------------------------------
    def check(self, lb: np.ndarray, ub: np.ndarray, tau: float | None = None, time_limit: float = 1.0, *,
              n_fixed: int | None = None, restricted_domains: bool = False) -> Evidence:
        """Solve the relaxation over the working bounds and return scoped Evidence
        (see the module docstring for the exact PASS / PRUNE / UNKNOWN guarantees).

        ``n_fixed`` defaults to the number of integer variables whose hull is a single
        value (a variable-level stand-in for the token count. Controllers pass the real
        one). ``restricted_domains`` is recorded as given (the LP cannot tell voluntary
        truncation from fixings).  ``time_limit`` (seconds, ``> 0``) is passed to the LP
        solver. Hitting it yields ``UNKNOWN``.
        """
        inst = self.inst
        tl = float(time_limit)
        if not (tl > 0.0) or tl == math.inf:
            raise ValueError("time_limit must be a positive finite number")
        if tau is not None and math.isnan(float(tau)):
            raise ValueError("tau must not be NaN")
        tau_f = None if tau is None or float(tau) == math.inf else float(tau)
        lo, hi, empty = self.hull_bounds(lb, ub)
        ii = inst.int_idx
        nf = int(np.sum(lo[ii] == hi[ii])) if n_fixed is None else int(n_fixed)
        scope = dict(cutoff=tau_f, restricted_domains=bool(restricted_domains), n_fixed=nf)
        info: dict[str, Any] = {"backend": self.backend}
        if empty.any():
            bad = np.nonzero(empty)[0]
            info.update({"cause": "empty_domain", "variables": bad[:20].tolist(), "n_empty": int(bad.size)})
            return Evidence(PRUNE, "lp_infeasible", tolerance_based=False, info=info, **scope)

        out: _LPOutcome = self._backend.solve(lo, hi, tl)
        self.n_solves += 1
        self.last_status = out.status
        info["lp_status"] = out.status
        info["iterations"] = out.iterations

        if out.status == "infeasible":
            if out.ray is not None:
                b_pos, mag_pos = lagrangian_bound(inst.A, self.lhs, self.rhs, lo, hi, np.zeros(inst.n), out.ray)
                b_neg, mag_neg = lagrangian_bound(inst.A, self.lhs, self.rhs, lo, hi, np.zeros(inst.n), -out.ray)
                margin, mag = (b_pos, mag_pos) if b_pos >= b_neg else (b_neg, mag_neg)
                info["farkas_margin"] = margin
                if margin > FARKAS_TOL * max(1.0, mag):
                    info["certified"] = True
                    return Evidence(PRUNE, "lp_infeasible", tolerance_based=True, info=info, **scope)
                info["certified"] = False
                return Evidence(UNKNOWN, "lp_infeasible_uncertified", info=info, **scope)
            if self.backend == "highs":
                info["certified"] = False              # HiGHS gives no ray through scipy
                return Evidence(PRUNE, "lp_infeasible", tolerance_based=True, info=info, **scope)
            info["certified"] = False
            return Evidence(UNKNOWN, "lp_status_unclear", info=info, **scope)
        if out.status == "unbounded":
            self.bound = -math.inf
            return Evidence(UNKNOWN, "lp_unbounded", bound=-math.inf, info=info, **scope)
        if out.status != "optimal":
            return Evidence(UNKNOWN, "lp_limit", info=info, **scope)

        # optimal ---------------------------------------------------------------------
        x = np.asarray(out.x, dtype=np.float64)
        self.x, self.duals, self.redcost = x, out.y, out.redcost
        obj = float(out.obj)
        info["lp_obj"] = obj
        bound_y, _ = lagrangian_bound(inst.A, self.lhs, self.rhs, lo, hi, inst.c, out.y)
        if math.isfinite(bound_y):
            bound = bound_y
            info["bound_kind"] = "dual"
            if bound_y > obj + 1e-6 * max(1.0, abs(obj)):
                info["bound_inconsistent"] = True          # cannot happen for an exact optimum, kept for safety
                bound = obj
        else:
            bound = obj
            info["bound_kind"] = "primal_optimal"
        self.bound = bound
        info["x"] = x
        if tau_f is not None and bound > tau_f + CUTOFF_TOL * max(1.0, abs(tau_f)):
            return Evidence(PRUNE, "lp_bound_above_cutoff", bound=bound, tolerance_based=True, info=info, **scope)

        # witness? ----------------------------------------------------------------------
        xi = x[ii]
        integral = bool(np.all(np.abs(xi - np.round(xi)) <= INTEGRALITY_TOL)) if ii.size else True
        if not integral:
            info["n_fractional"] = int(np.sum(np.abs(xi - np.round(xi)) > INTEGRALITY_TOL))
            return Evidence(UNKNOWN, "lp_fractional", bound=bound, info=info, **scope)
        xr = x.copy()
        xr[ii] = np.round(xi)
        in_dom = bool(np.all(xr[ii] >= lo[ii] - 1e-9) and np.all(xr[ii] <= hi[ii] + 1e-9))
        if in_dom:
            for i in ii:
                d = inst.domains[i] if inst.domains is not None else None
                if d is not None and not np.any(d == int(xr[i])):
                    in_dom = False
                    break
        if not in_dom:
            return Evidence(UNKNOWN, "lp_out_of_domain", bound=bound, info=info, **scope)
        ok, vinfo = inst.verify(xr, tau=tau_f)
        info["verify"] = {k: v for k, v in vinfo.items() if isinstance(v, (int, float, str, bool)) or v is None}
        if not ok:
            return Evidence(UNKNOWN, "lp_witness_failed_verify", bound=bound, info=info, **scope)
        return Evidence(PASS, "lp_integral_witness", witness=xr, bound=bound, tolerance_based=True, info=info, **scope)

    def solve_x(self, lb: np.ndarray, ub: np.ndarray, time_limit: float = 1.0) -> np.ndarray | None:
        """The LP optimum over the working bounds, or ``None``. No Evidence, no verification.

        The relaxation of :meth:`check` (same hull bounds, same warm-started backend) solved
        for its PRIMAL POINT only, for callers that want LP values rather than a verdict (the
        ``lp_residual`` prior of :class:`cgmde.controller.propose.Proposer`). Returns a copy of
        the ``(n,)`` float64 optimum when the backend reports ``optimal``, else ``None`` (an
        empty working domain, infeasible, unbounded, time limit). Counts in ``n_solves`` and
        sets ``last_status`` when the backend is called. ``x`` / ``duals`` / ``redcost`` /
        ``bound``, which describe the last :meth:`check`, are left untouched.
        """
        tl = float(time_limit)
        if not (tl > 0.0) or tl == math.inf:
            raise ValueError("time_limit must be a positive finite number")
        lo, hi, empty = self.hull_bounds(lb, ub)
        if empty.any():
            return None
        out: _LPOutcome = self._backend.solve(lo, hi, tl)
        self.n_solves += 1
        self.last_status = out.status
        if out.status != "optimal" or out.x is None:
            return None
        return np.array(out.x, dtype=np.float64, copy=True)

    def close(self) -> None:
        """Drop the backend LP (the object cannot be used afterwards)."""
        self._backend = None
