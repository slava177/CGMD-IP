"""Signed activity-bound propagation over a :class:`~cgmde.state.PartialState`.

Implements activity-bound propagation on the linear rows of an instance and the
transactional block check.

For every row ``j`` the propagator computes from the WORKING bounds

    minact_j = sum_i min(a_ji lb_i, a_ji ub_i)      maxact_j = sum_i max(...)

counting infinite contributions separately (an infinite contribution makes the
corresponding activity bound ``-inf`` / ``+inf`` and the row uninformative on
that side).  A row is contradictory when

    LE / EQ:  minact_j > b_j + tol        GE / EQ:  maxact_j < b_j - tol

with ``tol = atol + rtol * max(|b_j|, |activity|)``.  Otherwise every variable
of the row is tightened: for ``LE`` (and ``EQ``) ``a_ji x_i <= b_j - (minact_j -
contrib_min_ji) + tol`` gives a new upper bound when ``a_ji > 0`` and a new lower
bound when ``a_ji < 0``. For ``GE`` (and ``EQ``) symmetrically with ``maxact``.
Integer bounds are rounded inward with the integrality tolerance (``1e-6``), so
a derived ``x <= 2.9999995`` keeps ``3``: rounding is always towards keeping
values, never towards excluding them.  Continuous bounds are only tightened by
a relative improvement of at least ``min_cont_improve`` (this guarantees
termination of the fixpoint loop. Infinite bounds are always replaced).  The
:class:`~cgmde.state.PartialState` mirrors every bound change into token
admissibility and records implied fixings, and the rows of every changed
variable are re-queued until nothing changes (worklist fixpoint).

Soundness guarantee: every bound accepted by :meth:`Propagator.propagate` is
satisfied by EVERY feasible completion of the state (within the tolerances),
and ``PRUNE`` is returned only when no completion exists that respects the
working domains.  A ``PRUNE`` derived while a heuristic restriction is active
carries ``restricted_domains=True`` and only rejects the restricted task.
Propagation is a necessary-condition check: a partial assignment without
feasible completion can still come back ``UNKNOWN`` (e.g. a Hall violation in
an assignment problem).

Conflict explanation: ``Evidence.implicated`` of a ``PRUNE`` lists the
voluntary decision tokens the contradiction depends on: the decisions whose
variables appear in the contradicting row plus, transitively, the decisions
named by the reasons (``{'row': j}`` / ``{'decision': t}``) of the current bounds
of those variables. A categorical group is explained as a unit (its implied
``lb = 1`` depends on the removal of every other alternative).

Complexity: one pass costs ``O(nnz(rows in the worklist))`` in vectorised numpy.
The Python-level loop is over accepted bound changes only, never over all rows.
``propagate(state, touched_vars)`` seeds the worklist with the rows of the
touched variables (csc column slices). ``touched_vars=None`` processes every
row once (root propagation, remask replay).

DUAL FIXING (``dual_fixing=True``, off by default, and then nothing below runs).
After the bound fixpoint, an integer VAR-token variable ``i`` with ``c_i > 0`` is
fixed at its working LOWER bound (``c_i < 0``: at its UPPER bound) when moving it
there cannot violate any row: every row in which that move lowers a ``>=``-side
activity (a GE or EQ row with ``a_ji > 0`` for ``c_i > 0``, ``a_ji < 0`` for
``c_i < 0``) is already guaranteed on that side, ``minact_j >= b_j - tol``, and
every row in which it raises a ``<=``-side activity is guaranteed there,
``maxact_j <= b_j + tol`` (the classical dual fixing / "no down-locks" rule of MIP
presolve, applied to the residual problem of the current state). Set cover: a
column all of whose rows are already covered is fixed to 0. Independent set: a
vertex all of whose clique rows are already closed by the other vertices at 0 is
fixed to 1. Guarantee (OPTIMALITY): every feasible completion of
the state maps to one respecting the fixings that is feasible and no more
expensive, so at least one OPTIMAL completion always survives and a state with a
feasible completion is never pruned by it. Feasible but dominated completions are
removed on purpose. Such a fixing only ever keeps rows guaranteed, so several
variables are fixed at once and the pass repeats with the ordinary propagation
until nothing changes. Fixings are implications (``reason = {'dual_fix': i,
'rows': ...}``), counted in ``n_dual_fixed``. GROUP-token, non-token and
continuous variables are never dual-fixed. Only rows whose activity bounds changed
in this call can release a lock, so a call touches the candidates of those rows
only (every candidate at a root call).
"""
from __future__ import annotations

from typing import Any, Iterable, Sequence

import numpy as np
import scipy.sparse as sp

from cgmde.instance import GE, GROUP_TOKEN, LE, VAR_TOKEN, Instance
from cgmde.state import Contradiction, PartialState
from cgmde.status import PASS, PRUNE, UNKNOWN, Evidence

__all__ = ["Contradiction", "Propagator", "changed_vars"]

_INT_EPS = 1e-6


def changed_vars(state: PartialState, mark: int) -> np.ndarray:
    """Sorted variables whose working bounds changed on the trail after ``mark``."""
    vs = {int(e[1]) for e in state.trail[mark:] if e[0] == "lb" or e[0] == "ub"}
    return np.fromiter(sorted(vs), dtype=np.int64, count=len(vs))


def _slices(indptr: np.ndarray, ids: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Concatenated ``indptr`` slices of ``ids``: ``(flat entry indices, owner position)``."""
    ids = np.asarray(ids, dtype=np.int64)
    if ids.size == 0:
        return np.zeros(0, np.int64), np.zeros(0, np.int64)
    starts = indptr[ids]
    counts = indptr[ids + 1] - starts
    total = int(counts.sum())
    if total == 0:
        return np.zeros(0, np.int64), np.zeros(0, np.int64)
    owner = np.repeat(np.arange(ids.size, dtype=np.int64), counts)
    offs = np.cumsum(counts) - counts
    idx = starts[owner] + np.arange(total, dtype=np.int64) - offs[owner]
    return idx, owner


def _best_per_col(cols: np.ndarray, vals: np.ndarray, mask: np.ndarray, ascending: bool) -> np.ndarray:
    """Entry indices selecting, per column, the smallest (ascending) or largest value among ``mask``."""
    sel = np.nonzero(mask)[0]
    if sel.size == 0:
        return sel
    key = vals[sel] if ascending else -vals[sel]
    sel = sel[np.lexsort((key, cols[sel]))]
    c = cols[sel]
    first = np.ones(sel.size, dtype=bool)
    first[1:] = c[1:] != c[:-1]
    return sel[first]


# ---------------------------------------------------------------------------
class Propagator:
    """Activity-bound propagator and transactional block checker for one instance.

    ``atol`` / ``rtol`` are the row feasibility tolerances (Conventions),
    ``min_cont_improve`` the minimal relative improvement accepted for a continuous
    bound, ``max_passes`` a safety cap on worklist passes (reaching it returns
    ``UNKNOWN`` with ``info['fixpoint'] = False``. Every bound applied so far
    remains valid).  The matrix is copied once (explicit zeros removed) into csr
    and csc form. The instance itself is never modified.  ``dual_fixing`` switches
    on the optimality-based dual fixing of the module docstring (default off).
    """

    def __init__(self, inst: Instance, atol: float = 1e-6, rtol: float = 1e-9,
                 min_cont_improve: float = 1e-3, max_passes: int = 100_000, dual_fixing: bool = False):
        self.inst = inst
        A = sp.csr_matrix(inst.A, dtype=np.float64, copy=True)
        A.eliminate_zeros()
        A.sum_duplicates()
        A.sort_indices()
        self.A: sp.csr_matrix = A
        self.Acsc: sp.csc_matrix = A.tocsc()
        self.Acsc.sort_indices()
        self.b = np.asarray(inst.b, dtype=np.float64)
        self.sense = np.asarray(inst.sense, dtype=np.int8)
        self.is_int = np.asarray(inst.is_int, dtype=bool)
        self.atol = float(atol)
        self.rtol = float(rtol)
        self.min_cont_improve = float(min_cont_improve)
        self.max_passes = int(max_passes)
        self._n_blocks = 0
        self.dual_fixing = bool(dual_fixing)
        self.n_dual_fixed = 0
        if self.dual_fixing:
            self._init_dual()

    # -- public API ------------------------------------------------------------------
    def propagate(self, state: PartialState, touched_vars: np.ndarray | None = None) -> Evidence:
        """Propagate ``state`` to a fixpoint starting from the rows of ``touched_vars``.

        Guarantees: the state is only ever tightened, every change is on the trail
        with reason ``{'row': j}`` (so the caller can ``rollback``), and

        * ``PRUNE``   -- no completion respecting the working domains exists
          (``reason`` in ``row_contradiction | empty_domain | bound_crossing``,
          ``implicated`` = explaining decision tokens, ``info['row']`` = the row).
        * ``PASS``    -- every token is fixed, the instance is a pure IP and
          ``inst.verify`` accepted the decoded vector (``witness``).
        * ``UNKNOWN`` -- otherwise (``info['all_tokens_fixed']`` is True for a MILP
          whose integer part is complete and needs recourse. ``info['fixpoint']``
          is False only when ``max_passes`` was hit).

        ``touched_vars=None`` processes all rows.  Scope (``restricted_domains``,
        ``n_fixed``) is recorded on every result. ``tolerance_based`` is True.
        """
        m = self.A.shape[0]
        if touched_vars is None:
            rows = np.arange(m, dtype=np.int64)
        else:
            rows = self._rows_of(np.asarray(touched_vars, dtype=np.int64).ravel())
        start = state.snapshot()
        n_passes = n_visited = 0
        root = touched_vars is None
        touched: list[np.ndarray] = []          # rows whose activity bounds may have changed (dual fixing)
        while True:
            while rows.size:
                if n_passes >= self.max_passes:
                    return self._finish(state, start, n_passes, n_visited, fixpoint=False)
                n_passes += 1
                n_visited += int(rows.size)
                mark = state.snapshot()
                try:
                    bad = self._pass(state, rows)
                except Contradiction as exc:
                    return self._prune_exception(state, exc, start, n_passes, n_visited)
                if bad is not None:
                    return self._prune_row(state, bad, start, n_passes, n_visited)
                if self.dual_fixing:
                    touched.append(rows)
                rows = self._rows_of(changed_vars(state, mark))
            if not self.dual_fixing:
                break
            # bound fixpoint reached: dual-fix what it allows, then propagate the fixings (module docstring)
            mark = state.snapshot()
            cand_rows = np.unique(np.concatenate(touched)) if touched else np.zeros(0, np.int64)
            touched = []
            try:
                n_new = self._dual_pass(state, cand_rows, root)
            except Contradiction as exc:
                return self._prune_exception(state, exc, start, n_passes, n_visited)
            root = False
            if n_new == 0:
                break
            rows = self._rows_of(changed_vars(state, mark))
        return self._finish(state, start, n_passes, n_visited, fixpoint=True)

    def try_block(self, state: PartialState, block: Sequence[tuple[int, int]]) -> tuple[Evidence, int]:
        """Snapshot, apply ``block`` as voluntary decisions, propagate. Return ``(evidence, mark)``.

        The caller keeps the state on ``PASS`` / ``UNKNOWN`` or calls
        ``state.rollback(mark)`` to undo the whole block and its implications.  A
        candidate that is already inadmissible yields ``PRUNE`` with reason ``'inadmissible_candidate'`` scoped to this block
        (``info['block']``), without propagating. ``implicated`` then explains why
        the candidate was ruled out.  Decisions are recorded with reason
        ``{'decision': t, 'block': id}``.
        """
        mark = state.snapshot()
        self._n_blocks += 1
        bid = self._n_blocks
        for t, a in block:
            t, a = int(t), int(a)
            if not state.is_admissible(t, a):
                vars_ = [state.cand_var(t, a)] if 0 <= a < state.tokens.n_cands(t) else []
                ev = Evidence(PRUNE, reason="inadmissible_candidate",
                              restricted_domains=state.restricted_domains,
                              n_fixed=int(np.count_nonzero(state.fixed >= 0)),
                              implicated=self._explain(state, vars_=vars_), tolerance_based=True,
                              info={"token": t, "cand": a, "block": bid, "row": None,
                                    "block_tokens": [int(x[0]) for x in block]})
                return ev, mark
            state.fix(t, a, True, {"decision": t, "block": bid})
        ev = self.propagate(state, touched_vars=changed_vars(state, mark))
        ev.info.setdefault("block", bid)
        return ev, mark

    # -- helpers -----------------------------------------------------------------------
    def _rows_of(self, vars_: np.ndarray) -> np.ndarray:
        idx, _ = _slices(self.Acsc.indptr, vars_)
        return np.unique(self.Acsc.indices[idx]).astype(np.int64)

    def _cont_improves(self, old: np.ndarray, delta: np.ndarray) -> np.ndarray:
        with np.errstate(invalid="ignore"):
            return ~np.isfinite(old) | (delta > self.min_cont_improve * np.maximum(1.0, np.abs(old)))

    def _pass(self, state: PartialState, rows: np.ndarray) -> dict[str, Any] | None:
        """One vectorised pass over ``rows``: contradiction test, then bound tightening.

        Returns a dict describing the first contradicting row, or ``None`` after
        applying every improving bound through ``state.tighten_var`` (which may
        raise :class:`Contradiction` when a rounded bound empties a domain).
        """
        A = self.A
        idx, owner = _slices(A.indptr, rows)
        if idx.size == 0:
            return None
        R = int(rows.size)
        cols = A.indices[idx]
        a = A.data[idx]
        lo = state.lb_work[cols]
        hi = state.ub_work[cols]
        pos = a > 0.0
        with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
            minc = np.where(pos, a * lo, a * hi)
            maxc = np.where(pos, a * hi, a * lo)
            fmin = np.isfinite(minc)
            fmax = np.isfinite(maxc)
            minc_f = np.where(fmin, minc, 0.0)
            maxc_f = np.where(fmax, maxc, 0.0)
            min_fin = np.bincount(owner, weights=minc_f, minlength=R)
            max_fin = np.bincount(owner, weights=maxc_f, minlength=R)
            min_ninf = np.bincount(owner[~fmin], minlength=R)
            max_ninf = np.bincount(owner[~fmax], minlength=R)
            b = self.b[rows]
            s = self.sense[rows]
            minact = np.where(min_ninf > 0, -np.inf, min_fin)
            maxact = np.where(max_ninf > 0, np.inf, max_fin)
            tol_min = self.atol + self.rtol * np.maximum(np.abs(b), np.where(min_ninf > 0, 0.0, np.abs(min_fin)))
            tol_max = self.atol + self.rtol * np.maximum(np.abs(b), np.where(max_ninf > 0, 0.0, np.abs(max_fin)))
            bad_le = (s != GE) & (minact > b + tol_min)
            bad_ge = (s != LE) & (maxact < b - tol_max)
            bad = bad_le | bad_ge
            if bad.any():
                k = int(np.argmax(bad))
                return {"row": int(rows[k]), "sense": int(s[k]), "b": float(b[k]),
                        "minact": float(minact[k]), "maxact": float(maxact[k]),
                        "violation": "min_activity_above_rhs" if bad_le[k] else "max_activity_below_rhs",
                        "tol": float(tol_min[k] if bad_le[k] else tol_max[k])}
            # -- tightening ------------------------------------------------------------
            ob, os_ = b[owner], s[owner]
            rest_min = min_fin[owner] - minc_f
            rest_max = max_fin[owner] - maxc_f
            ok_le = (os_ != GE) & ((min_ninf[owner] - (~fmin).astype(np.int64)) == 0)
            ok_ge = (os_ != LE) & ((max_ninf[owner] - (~fmax).astype(np.int64)) == 0)
            tol_le = self.atol + self.rtol * np.maximum(np.abs(ob), np.abs(rest_min))
            tol_ge = self.atol + self.rtol * np.maximum(np.abs(ob), np.abs(rest_max))
            bnd_le = (ob - rest_min + tol_le) / a      # a x_i <= ...: ub if a > 0, lb if a < 0
            bnd_ge = (ob - rest_max - tol_ge) / a      # a x_i >= ...: lb if a > 0, ub if a < 0
            ub_new = np.where(pos, bnd_le, bnd_ge)
            ub_ok = np.where(pos, ok_le, ok_ge)
            lb_new = np.where(pos, bnd_ge, bnd_le)
            lb_ok = np.where(pos, ok_ge, ok_le)
            isint = self.is_int[cols]
            ub_new = np.where(isint, np.floor(ub_new + _INT_EPS), np.maximum(ub_new, lo))
            lb_new = np.where(isint, np.ceil(lb_new - _INT_EPS), np.minimum(lb_new, hi))
            ub_imp = ub_ok & np.where(isint, ub_new < hi - 0.5, self._cont_improves(hi, hi - ub_new))
            lb_imp = lb_ok & np.where(isint, lb_new > lo + 0.5, self._cont_improves(lo, lb_new - lo))
        for e in _best_per_col(cols, ub_new, ub_imp, ascending=True):
            state.tighten_var(int(cols[e]), ub=float(ub_new[e]), reason={"row": int(rows[owner[e]])})
        for e in _best_per_col(cols, lb_new, lb_imp, ascending=False):
            state.tighten_var(int(cols[e]), lb=float(lb_new[e]), reason={"row": int(rows[owner[e]])})
        return None

    # -- dual fixing ---------------------------------------------------------------------
    def _init_dual(self) -> None:
        """Static lock structure of dual fixing (module docstring), for the csc and the csr entries.

        ``_dual_dir[i]`` is +1 (``c_i > 0``: fix at the lower bound), -1 (``c_i < 0``: at the upper
        bound) or 0. ``_dual_elig[i]``: an integer VAR-token variable with ``c_i != 0``. An entry
        ``(j, i)`` LOCKS the move of ``i`` towards its preferred bound on the ``>=`` side
        (``_lock_ge``: the move lowers the activity of a GE / EQ row, released once
        ``minact_j >= b_j - tol``) or on the ``<=`` side (``_lock_le``: it raises the activity of an
        LE / EQ row, released once ``maxact_j <= b_j + tol``).
        """
        inst = self.inst
        n, m = self.A.shape[1], self.A.shape[0]
        tk = inst.tokens()
        c = np.asarray(inst.c, dtype=np.float64)
        vt = np.asarray(tk.var_token, dtype=np.int64)
        var_tok = np.zeros(n, dtype=bool)
        has = vt >= 0
        var_tok[has] = np.asarray(tk.kind)[vt[has]] == VAR_TOKEN
        self._dual_dir = np.where(c > 1e-12, 1, np.where(c < -1e-12, -1, 0)).astype(np.int8)
        self._dual_elig = var_tok & self.is_int & (self._dual_dir != 0)

        def locks(col: np.ndarray, row: np.ndarray, a: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            d = self._dual_dir[col]
            pos = a > 0.0
            lowers = ((d > 0) & pos) | ((d < 0) & ~pos)          # the move lowers the row activity
            raises = ((d > 0) & ~pos) | ((d < 0) & pos)          # ... or raises it
            s = self.sense[row]
            elig = self._dual_elig[col]
            return lowers & (s != LE) & elig, raises & (s != GE) & elig

        Ac = self.Acsc
        self._lock_ge, self._lock_le = locks(np.repeat(np.arange(n, dtype=np.int64), np.diff(Ac.indptr)),
                                             Ac.indices.astype(np.int64), Ac.data)
        A = self.A
        self._lock_ge_r, self._lock_le_r = locks(A.indices.astype(np.int64),
                                                 np.repeat(np.arange(m, dtype=np.int64), np.diff(A.indptr)),
                                                 A.data)

    def _guaranteed(self, state: PartialState, rows: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Per row of ``rows``: guaranteed on the ``>=`` side (``minact >= b - tol``) and on the ``<=``
        side (``maxact <= b + tol``) under the working bounds, with the tolerances of :meth:`_pass`."""
        A = self.A
        R = int(rows.size)
        idx, owner = _slices(A.indptr, rows)
        cols = A.indices[idx]
        a = A.data[idx]
        lo = state.lb_work[cols]
        hi = state.ub_work[cols]
        pos = a > 0.0
        with np.errstate(invalid="ignore", over="ignore"):
            minc = np.where(pos, a * lo, a * hi)
            maxc = np.where(pos, a * hi, a * lo)
            fmin = np.isfinite(minc)
            fmax = np.isfinite(maxc)
            min_fin = np.bincount(owner, weights=np.where(fmin, minc, 0.0), minlength=R)
            max_fin = np.bincount(owner, weights=np.where(fmax, maxc, 0.0), minlength=R)
            min_ninf = np.bincount(owner[~fmin], minlength=R)
            max_ninf = np.bincount(owner[~fmax], minlength=R)
        b = self.b[rows]
        tol_min = self.atol + self.rtol * np.maximum(np.abs(b), np.where(min_ninf > 0, 0.0, np.abs(min_fin)))
        tol_max = self.atol + self.rtol * np.maximum(np.abs(b), np.where(max_ninf > 0, 0.0, np.abs(max_fin)))
        ge_ok = (min_ninf == 0) & (min_fin >= b - tol_min)
        le_ok = (max_ninf == 0) & (max_fin <= b + tol_max)
        return ge_ok, le_ok

    def _dual_pass(self, state: PartialState, rows: np.ndarray, root: bool) -> int:
        """Dual-fix every eligible unfixed variable whose locks are all released. Returns how many.

        Candidates: at a root call every eligible unfixed variable, otherwise those with a lock in
        one of ``rows`` (the rows whose activity bounds this call changed) that is now released --
        a lock can only be released by a change of its row. Each candidate is fixed iff every one of
        its locks is released. Fixings keep rows guaranteed (module docstring), so they are applied
        together. Raises :class:`Contradiction` only through ``state.tighten_var`` (never expected).
        """
        unfixed = self._dual_elig & (state.lb_work < state.ub_work)
        if root:
            cand = np.flatnonzero(unfixed).astype(np.int64)
        else:
            if rows.size == 0:
                return 0
            ge_ok, le_ok = self._guaranteed(state, rows)
            idx, owner = _slices(self.A.indptr, rows)
            rel = (self._lock_ge_r[idx] & ge_ok[owner]) | (self._lock_le_r[idx] & le_ok[owner])
            cols = self.A.indices[idx[rel]]
            cand = np.unique(cols[unfixed[cols]]).astype(np.int64)
        if cand.size == 0:
            return 0
        idx, owner = _slices(self.Acsc.indptr, cand)
        lk = self._lock_ge[idx] | self._lock_le[idx]
        idx, owner = idx[lk], owner[lk]
        lock_rows = self.Acsc.indices[idx].astype(np.int64)
        blocked = np.zeros(cand.size, dtype=bool)
        if idx.size:
            urows, inv = np.unique(lock_rows, return_inverse=True)
            ge_ok, le_ok = self._guaranteed(state, urows)
            released = (~self._lock_ge[idx] | ge_ok[inv]) & (~self._lock_le[idx] | le_ok[inv])
            blocked = np.bincount(owner[~released], minlength=cand.size) > 0
        n_fixed = 0
        starts = np.searchsorted(owner, np.arange(cand.size + 1))   # entries are grouped by owner
        for k in np.flatnonzero(~blocked):
            i = int(cand[k])
            reason = {"dual_fix": i, "rows": tuple(int(j) for j in lock_rows[starts[k]:starts[k + 1]])}
            if self._dual_dir[i] > 0:
                state.tighten_var(i, ub=float(state.lb_work[i]), reason=reason)
            else:
                state.tighten_var(i, lb=float(state.ub_work[i]), reason=reason)
            n_fixed += 1
        self.n_dual_fixed += n_fixed
        return n_fixed

    # -- explanation -------------------------------------------------------------------
    def _explain(self, state: PartialState, rows: Iterable[int] = (), vars_: Iterable[int] = (),
                 reasons: Iterable[dict | None] = ()) -> list[int]:
        """Decision tokens that the given rows / variables / reasons transitively depend on.

        Visiting a row visits its variables. Visiting a variable adds its token if
        that is a voluntary decision and follows the reasons of its current bounds
        (``'decision'`` -> add, ``'row'`` -> visit that row). A GROUP token is
        visited as a unit.  Terminates since rows and variables are visited once.
        """
        tk = state.tokens
        A = self.A
        implicated: set[int] = set()
        seen_rows: set[int] = set()
        seen_vars: set[int] = set()
        row_queue: list[int] = []
        var_queue: list[int] = []

        def push_reason(r: dict | None) -> None:
            if not r:
                return
            d = r.get("decision")
            if d is not None:
                implicated.add(int(d))
            j = r.get("row")
            if j is not None and j >= 0 and j not in seen_rows:
                seen_rows.add(int(j))
                row_queue.append(int(j))
            for j in r.get("rows", ()):            # a dual fixing depends on every row it released
                if j not in seen_rows:
                    seen_rows.add(int(j))
                    row_queue.append(int(j))

        def push_var(i: int) -> None:
            if i not in seen_vars:
                seen_vars.add(i)
                var_queue.append(i)

        for r in reasons:
            push_reason(r)
        for j in rows:
            if j is not None and j >= 0 and j not in seen_rows:
                seen_rows.add(int(j))
                row_queue.append(int(j))
        for i in vars_:
            push_var(int(i))
        while row_queue or var_queue:
            while var_queue:
                i = var_queue.pop()
                t = int(tk.var_token[i])
                if t >= 0 and state.decision[t]:
                    implicated.add(t)
                push_reason(state.reason_lb[i])
                push_reason(state.reason_ub[i])
                if t >= 0 and tk.kind[t] == GROUP_TOKEN:
                    for g in tk.cands(t):
                        push_var(int(g))
            if row_queue:
                j = row_queue.pop()
                for i in A.indices[A.indptr[j]:A.indptr[j + 1]]:
                    push_var(int(i))
        return sorted(implicated)

    # -- evidence construction ---------------------------------------------------------
    def _scope(self, state: PartialState, start: int, n_passes: int, n_visited: int) -> dict[str, Any]:
        n_tight = sum(1 for e in state.trail[start:] if e[0] == "lb" or e[0] == "ub")
        return {"n_passes": n_passes, "n_rows_visited": n_visited, "n_tightened": n_tight,
                "all_tokens_fixed": state.all_fixed()}

    def _prune_row(self, state: PartialState, bad: dict, start: int, n_passes: int, n_visited: int) -> Evidence:
        return Evidence(PRUNE, reason="row_contradiction", restricted_domains=state.restricted_domains,
                        n_fixed=int(np.count_nonzero(state.fixed >= 0)),
                        implicated=self._explain(state, rows=[bad["row"]]), tolerance_based=True,
                        info={**bad, **self._scope(state, start, n_passes, n_visited)})

    def _prune_exception(self, state: PartialState, exc: Contradiction, start: int,
                         n_passes: int, n_visited: int) -> Evidence:
        rows = [exc.row] if exc.row is not None else []
        vars_ = [exc.var] if exc.var is not None else []
        return Evidence(PRUNE, reason=exc.kind, restricted_domains=state.restricted_domains,
                        n_fixed=int(np.count_nonzero(state.fixed >= 0)),
                        implicated=self._explain(state, rows=rows, vars_=vars_, reasons=[exc.reason]),
                        tolerance_based=True,
                        info={"row": exc.row, "token": exc.token, "var": exc.var, "message": str(exc),
                              **self._scope(state, start, n_passes, n_visited)})

    def _finish(self, state: PartialState, start: int, n_passes: int, n_visited: int, fixpoint: bool) -> Evidence:
        info = {**self._scope(state, start, n_passes, n_visited), "fixpoint": fixpoint, "row": None}
        n_fixed = int(np.count_nonzero(state.fixed >= 0))
        if fixpoint and info["all_tokens_fixed"] and self.inst.is_pure_ip:
            x, _ = state.partial_vector()
            ok, vinfo = self.inst.verify(x, atol=self.atol, rtol=self.rtol)
            info["objective"] = vinfo.get("objective")
            if ok:
                return Evidence(PASS, reason="all_fixed_verified", restricted_domains=state.restricted_domains,
                                n_fixed=n_fixed, witness=x, tolerance_based=True, info=info)
            # complete integer assignment that fails verification: the completion set is empty
            viol_rows = [int(j) for j in np.nonzero(self.inst.violation(x) > self.atol)[0]]
            info.update({"verify_reason": vinfo.get("reason"), "violated_rows": viol_rows})
            return Evidence(PRUNE, reason="verify_failed", restricted_domains=state.restricted_domains,
                            n_fixed=n_fixed, implicated=self._explain(state, rows=viol_rows),
                            tolerance_based=True, info=info)
        reason = "fixpoint" if fixpoint else "pass_limit"
        if fixpoint and info["all_tokens_fixed"]:
            reason = "all_tokens_fixed_needs_recourse"
        return Evidence(UNKNOWN, reason=reason, restricted_domains=state.restricted_domains,
                        n_fixed=n_fixed, tolerance_based=True, info=info)
