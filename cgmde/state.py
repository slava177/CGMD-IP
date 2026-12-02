"""Partial decoding state: token admissibility, working bounds, trail, rollback.

The :class:`PartialState` is the controller's transactional view of an
:class:`~cgmde.instance.Instance`.  It stores

* ``fixed[t]``        candidate index of token ``t`` or ``-1`` (MASK).
* ``decision[t]``     ``True`` if the fixing was a voluntary decision, ``False``
                      if it was implied (singleton admissible set).
* ``lb_work/ub_work`` working variable bounds implied by the original bounds,
                      the explicit domains, the fixings and every removal.
* ``adm``             a flat admissibility array over the ragged token candidates
                      (``tokens.offsets`` delimits the candidates of a token).

Token <-> variable bound mirroring:

* ``VAR_TOKEN`` (one integer variable ``i`` with finite domain ``D``): every
  admissible candidate value lies in ``[lb_work[i], ub_work[i]]`` and
  ``lb_work[i] == min`` / ``ub_work[i] == max`` of the admissible values.  A
  value strictly inside the bounds may still be inadmissible (interior removal
  of a gapped domain): the bounds are a relaxation of the working domain, so
  everything derived from bounds alone stays sound.
* ``GROUP_TOKEN`` (categorical block ``g`` tied by a ``sum == 1`` row):
  candidate ``a`` is admissible iff ``ub_work[g[a]] > 0.5``. Fixing the token to
  ``a`` sets ``lb_work[g[a]] = 1`` and ``ub_work[g[b]] = 0`` for every ``b != a``.
* When the admissible set of a token becomes a singleton the token is recorded
  as fixed with ``decision=False`` (implied).  Removing the last admissible
  candidate raises :class:`Contradiction` BEFORE any mutation, so the state is
  always internally consistent, even after a failed operation.

Every change is appended to a trail as ``(kind, index, old, new, reason)`` with
``kind in {'lb', 'ub', 'adm', 'fix'}``.  ``reason`` is a dict naming the
justification: ``{'row': j}`` for a propagation-derived change,
``{'decision': t}`` (optionally with ``'block'``) for the direct effect of a
voluntary fixing, ``{'original': True}`` for the original bounds, and anything
else (for example ``{'heuristic': 'topk'}``) for a heuristic restriction of the
working domain.  Changes whose reason is none of row / decision / original mark
the state as having *restricted domains*: a contradiction derived
while such a change is active is scoped to that restriction (see
``Evidence.restricted_domains``).  The bound reasons ``reason_lb[i]`` /
``reason_ub[i]`` (the reason of the LAST change of each working bound) let the
propagator explain a contradiction by the voluntary decisions it depends on.

``snapshot()`` returns a trail mark and ``rollback(mark)`` undoes everything
after the mark EXACTLY (bounds, admissibility, fixings, decision flags, bound
reasons and the restriction counter): the state after a rollback is
byte-identical to the state at the mark (:meth:`PartialState.state_dict`).

Complexity: every primitive is ``O(1)`` or ``O(#candidates of the token)``.
Nothing here loops over rows.  Row activities are the propagator's business
(:mod:`cgmde.propagate`), which recomputes them for the touched rows only.
"""
from __future__ import annotations

import math
from typing import Any, Iterable

import numpy as np

from cgmde.instance import GROUP_TOKEN, VAR_TOKEN, Instance, TokenSpec

__all__ = ["Contradiction", "PartialState", "is_restriction_reason"]

_EPS = 1e-9          # exact-arithmetic slack for bound crossing of continuous variables
_INT_EPS = 1e-6      # integrality tolerance (Conventions): bounds are rounded inward with it
#: Reason keys of changes that are NOT heuristic restrictions: propagation (``row``), decisions, the
#: original bounds, and the propagator's optimality-based dual fixing (``dual_fix``: an implication that
#: keeps an optimal completion, so a PRUNE after it still refutes the whole task).
_NON_RESTRICTION_KEYS = ("row", "decision", "original", "dual_fix")


class Contradiction(Exception):
    """Raised when an operation would empty a token's admissible set or cross bounds.

    Attributes: ``kind`` (``'empty_domain'``, ``'bound_crossing'``,
    ``'inadmissible_candidate'``, ``'replay_failed'``), ``row`` (the row named
    by the operation's reason, or ``None``), ``token`` / ``var`` (the token and
    variable involved, if any), ``reason`` (the reason dict of the operation
    that failed) and ``info`` (free-form payload).  Guarantee: the state that
    raised it is left unchanged by the failing operation.
    """

    def __init__(self, message: str, *, kind: str = "empty_domain", row: int | None = None,
                 token: int | None = None, var: int | None = None, reason: dict | None = None,
                 info: dict | None = None):
        super().__init__(message)
        self.kind = kind
        self.row = None if row is None else int(row)
        self.token = None if token is None else int(token)
        self.var = None if var is None else int(var)
        self.reason = reason
        self.info = dict(info or {})


def is_restriction_reason(reason: dict | None) -> bool:
    """True iff a change with this reason restricts the working domain heuristically.

    Row-derived (``'row'``), decision-derived (``'decision'``) and original-bound
    (``'original'``) changes are logically implied by the instance and the
    decisions, and dual fixings (``'dual_fix'``, `cgmde.propagate`) keep an optimal
    completion of every task they are applied to. Every other reason (``None`` included) is a heuristic restriction
    and scopes any contradiction derived from it.
    """
    if reason is None:
        return True
    return not any(k in reason for k in _NON_RESTRICTION_KEYS)


def _row_of(reason: dict | None) -> int | None:
    if reason is None:
        return None
    j = reason.get("row")
    return None if j is None or j < 0 else int(j)


# ---------------------------------------------------------------------------
class PartialState:
    """Transactional partial assignment over the tokens of one instance.

    Guarantees (invariants that hold between any two public calls, including
    after a :class:`Contradiction` was raised, see :meth:`check_invariants`):

    * ``n_admissible(t) >= 1`` for every token, and ``fixed[t] >= 0`` iff
      ``n_admissible(t) == 1``. A fixed token's only admissible candidate is
      ``fixed[t]``. ``decision[t]`` implies ``fixed[t] >= 0``.
    * The token <-> bound mirroring described in the module docstring.
    * ``lb_work <= ub_work``. Bounds only ever tighten between a snapshot and its
      rollback, and every change is on the trail.
    * ``rollback(mark)`` restores the exact state at ``mark``.

    Construction applies the ORIGINAL bounds (a group variable with ``ub == 0``
    is inadmissible from the start, one with ``lb == 1`` fixes its token as an
    implied fixing) and then clears the trail. Contradictory original bounds
    raise :class:`Contradiction` from the constructor.
    """

    def __init__(self, inst: Instance, tokens: TokenSpec | None = None):
        self.inst = inst
        self.tokens = inst.tokens() if tokens is None else tokens
        tk = self.tokens
        n, T = inst.n, tk.n_tokens
        n_cand = int(tk.cand_values.shape[0])
        self.fixed = np.full(T, -1, dtype=np.int64)
        self.decision = np.zeros(T, dtype=bool)
        self.lb_work = np.array(inst.lb, dtype=np.float64, copy=True)
        self.ub_work = np.array(inst.ub, dtype=np.float64, copy=True)
        self.adm = np.ones(n_cand, dtype=bool)
        self.n_adm = tk.sizes().astype(np.int64)
        # flat candidate -> owning token / variable it controls
        self._cand_token = np.repeat(np.arange(T, dtype=np.int64), tk.sizes())
        self._cand_var = np.where(tk.kind[self._cand_token] == VAR_TOKEN,
                                  tk.var[self._cand_token], tk.cand_values).astype(np.int64)
        # variable -> position of its candidate inside its group token (-1 otherwise)
        self._cand_pos = np.full(n, -1, dtype=np.int64)
        gc = tk.kind[self._cand_token] == GROUP_TOKEN
        if gc.any():
            pos = np.arange(n_cand, dtype=np.int64) - tk.offsets[self._cand_token]
            self._cand_pos[tk.cand_values[gc]] = pos[gc]
        self.reason_lb: list[dict | None] = [None] * n
        self.reason_ub: list[dict | None] = [None] * n
        self._n_restrictions = 0
        self.trail: list[tuple] = []
        # VAR tokens: working bounds start at the hull of the finite domain
        if T:
            mins = np.minimum.reduceat(tk.cand_values, tk.offsets[:-1])
            maxs = np.maximum.reduceat(tk.cand_values, tk.offsets[:-1])
            vt = np.nonzero(tk.kind == VAR_TOKEN)[0]
            self.lb_work[tk.var[vt]] = mins[vt].astype(np.float64)
            self.ub_work[tk.var[vt]] = maxs[vt].astype(np.float64)
        # original bounds of group variables that already exclude / force alternatives
        orig = {"original": True}
        is_group_var = self._cand_pos >= 0
        for v in np.nonzero(is_group_var & (inst.ub < 0.5))[0]:
            self._remove_cand(int(tk.var_token[v]), int(self._cand_pos[v]), orig, mirror=True, implied_fix=True)
        for v in np.nonzero(is_group_var & (inst.lb > 0.5))[0]:
            self.fix(int(tk.var_token[v]), int(self._cand_pos[v]), False, orig)
        # A token whose candidate set is a singleton ALREADY (an integer variable
        # with lb == ub, an explicit one-value `domains[i]`, a group with a single
        # alternative) is an implied fixing, exactly as one that becomes a
        # singleton later.  Without this the invariant "fixed[t] >= 0 iff
        # n_admissible(t) == 1" is false from construction on, `check_invariants`
        # fails, and `n_masked` / `mask_fraction` / `all_fixed` all
        # count a token that has nothing left to decide.
        for t in np.nonzero((self.n_adm == 1) & (self.fixed < 0))[0]:
            o0 = int(tk.offsets[t])
            a = int(np.nonzero(self.adm[o0:int(tk.offsets[t + 1])])[0][0])
            self.fix(int(t), a, False, orig)
        self.trail.clear()
        self._n_restrictions = 0

    # -- read-only views ----------------------------------------------------------
    @property
    def n_tokens(self) -> int:
        return int(self.fixed.shape[0])

    def admissible(self, t: int) -> np.ndarray:
        """Copy of the boolean admissibility array over the candidates of token ``t``."""
        return self.adm[self.tokens.offsets[t]:self.tokens.offsets[t + 1]].copy()

    def n_admissible(self, t: int) -> int:
        return int(self.n_adm[t])

    def is_admissible(self, t: int, a: int) -> bool:
        """True iff ``0 <= a < n_cands(t)`` and candidate ``a`` of token ``t`` is admissible."""
        if not (0 <= a < self.tokens.n_cands(t)):
            return False
        return bool(self.adm[self.tokens.offsets[t] + a])

    def masked_tokens(self) -> np.ndarray:
        """Sorted indices of the tokens that are not fixed."""
        return np.nonzero(self.fixed < 0)[0]

    def n_masked(self) -> int:
        return int(np.count_nonzero(self.fixed < 0))

    def mask_fraction(self) -> float:
        """Fraction of masked tokens (0.0 for an instance without tokens)."""
        return self.n_masked() / self.n_tokens if self.n_tokens else 0.0

    def decision_tokens(self) -> np.ndarray:
        """Sorted indices of the tokens fixed by a voluntary decision."""
        return np.nonzero(self.decision)[0]

    def all_fixed(self) -> bool:
        return bool(np.all(self.fixed >= 0))

    @property
    def restricted_domains(self) -> bool:
        """True iff some active trail entry is a heuristic restriction (it scopes contradictions)."""
        return self._n_restrictions > 0

    def partial_vector(self, x_base: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
        """``(x, is_masked)``: fixed tokens decoded into a copy of ``x_base``.

        Masked tokens and continuous variables keep the values of ``x_base``
        (default: the finite original lower bound, else 0).  ``is_masked`` has one
        entry per token.  ``x_base`` is never modified.
        """
        if x_base is None:
            x_base = np.where(np.isfinite(self.inst.lb), self.inst.lb, 0.0)
        x = self.tokens.decode(self.fixed, x_base)
        return x, self.fixed < 0

    def cand_var(self, t: int, a: int) -> int:
        """Variable controlled by candidate ``a`` of token ``t`` (the token's variable
        for a VAR token, the alternative's variable for a GROUP token)."""
        return int(self._cand_var[self.tokens.offsets[t] + a])

    # -- trail ---------------------------------------------------------------------
    def snapshot(self) -> int:
        """Trail mark. ``rollback(mark)`` undoes everything appended after it."""
        return len(self.trail)

    def rollback(self, mark: int) -> None:
        """Undo every trail entry after ``mark`` in reverse order (exact restoration)."""
        if mark < 0 or mark > len(self.trail):
            raise ValueError(f"bad trail mark {mark} (trail length {len(self.trail)})")
        trail = self.trail
        while len(trail) > mark:
            kind, idx, old, _new, reason = trail.pop()
            if kind == "lb":
                self.lb_work[idx], self.reason_lb[idx] = old
            elif kind == "ub":
                self.ub_work[idx], self.reason_ub[idx] = old
            elif kind == "adm":
                self.adm[idx] = True
                self.n_adm[self._cand_token[idx]] += 1
            elif kind == "fix":
                self.fixed[idx], self.decision[idx] = old
                continue
            else:  # pragma: no cover - defensive
                raise RuntimeError(f"unknown trail kind {kind!r}")
            if is_restriction_reason(reason):
                self._n_restrictions -= 1

    # -- mutation primitives ---------------------------------------------------------
    def _token_of_var(self, i: int) -> int | None:
        t = int(self.tokens.var_token[i])
        return t if t >= 0 else None

    def _set_lb(self, i: int, new: float, reason: dict | None) -> bool:
        old = float(self.lb_work[i])
        if new <= old:
            return False
        if new > self.ub_work[i] + _EPS:
            raise Contradiction(f"lb {new} > ub {self.ub_work[i]} for variable {i}", kind="bound_crossing",
                                row=_row_of(reason), var=i, token=self._token_of_var(i), reason=reason)
        new = min(float(new), float(self.ub_work[i]))     # absorb sub-EPS crossings exactly
        self.trail.append(("lb", int(i), (old, self.reason_lb[i]), new, reason))
        self.lb_work[i] = new
        self.reason_lb[i] = reason
        if is_restriction_reason(reason):
            self._n_restrictions += 1
        return True

    def _set_ub(self, i: int, new: float, reason: dict | None) -> bool:
        old = float(self.ub_work[i])
        if new >= old:
            return False
        if new < self.lb_work[i] - _EPS:
            raise Contradiction(f"ub {new} < lb {self.lb_work[i]} for variable {i}", kind="bound_crossing",
                                row=_row_of(reason), var=i, token=self._token_of_var(i), reason=reason)
        new = max(float(new), float(self.lb_work[i]))
        self.trail.append(("ub", int(i), (old, self.reason_ub[i]), new, reason))
        self.ub_work[i] = new
        self.reason_ub[i] = reason
        if is_restriction_reason(reason):
            self._n_restrictions += 1
        return True

    def _record_fix(self, t: int, a: int, decision: bool, reason: dict | None) -> None:
        old = (int(self.fixed[t]), bool(self.decision[t]))
        new = (int(a), bool(decision))
        if old == new:
            return
        self.trail.append(("fix", int(t), old, new, reason))
        self.fixed[t] = a
        self.decision[t] = decision

    def _sync_var_bounds(self, i: int, t: int, reason: dict | None, implied_fix: bool) -> None:
        """Snap the bounds of VAR-token variable ``i`` to the hull of its admissible values."""
        o0, o1 = self.tokens.offsets[t], self.tokens.offsets[t + 1]
        admv = self.adm[o0:o1]
        vals = self.tokens.cand_values[o0:o1][admv]
        self._set_lb(i, float(vals.min()), reason)
        self._set_ub(i, float(vals.max()), reason)
        if implied_fix and self.n_adm[t] == 1 and self.fixed[t] < 0:
            self._record_fix(t, int(np.nonzero(admv)[0][0]), False, reason)

    def _remove_cand(self, t: int, a: int, reason: dict | None, mirror: bool, implied_fix: bool) -> None:
        tk = self.tokens
        k = tk.offsets[t] + a
        if not self.adm[k]:
            return
        if self.n_adm[t] <= 1:
            raise Contradiction(f"removing the last admissible candidate of token {t}", kind="empty_domain",
                                row=_row_of(reason), token=t, var=int(self._cand_var[k]), reason=reason)
        self.trail.append(("adm", int(k), True, False, reason))
        self.adm[k] = False
        self.n_adm[t] -= 1
        if is_restriction_reason(reason):
            self._n_restrictions += 1
        if tk.kind[t] == GROUP_TOKEN:
            self._set_ub(int(tk.cand_values[k]), 0.0, reason)
            if implied_fix and self.n_adm[t] == 1 and self.fixed[t] < 0:
                o0 = tk.offsets[t]
                b = int(np.nonzero(self.adm[o0:tk.offsets[t + 1]])[0][0])
                self._set_lb(int(tk.cand_values[o0 + b]), 1.0, reason)
                self._record_fix(t, b, False, reason)
        elif mirror:
            self._sync_var_bounds(int(tk.var[t]), t, reason, implied_fix)

    # -- public mutations -------------------------------------------------------------
    def fix(self, t: int, a: int, decision: bool, reason: dict | None) -> None:
        """Fix token ``t`` to candidate ``a`` (``decision=True`` for a voluntary choice).

        Guarantees: afterwards ``fixed[t] == a``, ``a`` is the only admissible
        candidate and the variable bounds mirror it (VAR token: ``lb = ub =``
        value. GROUP token: chosen variable ``lb = 1``, the others ``ub = 0``).
        Raises :class:`Contradiction` (kind ``'inadmissible_candidate'``) if ``a``
        is not admissible, without changing the state.  Re-fixing to the same
        candidate is a no-op except that ``decision=True`` upgrades an implied
        fixing to a decision.  A decision's reason always carries ``'decision': t``.
        """
        t, a = int(t), int(a)
        tk = self.tokens
        if not self.is_admissible(t, a):
            raise Contradiction(f"candidate {a} of token {t} is not admissible", kind="inadmissible_candidate",
                                token=t, var=self.cand_var(t, a) if 0 <= a < tk.n_cands(t) else None,
                                reason=reason)
        if decision and (reason is None or "decision" not in reason):
            reason = dict(reason or {}, decision=t)
        if self.fixed[t] == a:
            if decision and not self.decision[t]:
                self._record_fix(t, a, True, reason)
            return
        o0, o1 = tk.offsets[t], tk.offsets[t + 1]
        others = np.nonzero(self.adm[o0:o1])[0]
        if tk.kind[t] == VAR_TOKEN:
            for b in others:
                if b != a:
                    self._remove_cand(t, int(b), reason, mirror=False, implied_fix=False)
            self._sync_var_bounds(int(tk.var[t]), t, reason, implied_fix=False)
        else:
            for b in others:
                if b != a:
                    self._remove_cand(t, int(b), reason, mirror=True, implied_fix=False)
            self._set_lb(int(tk.cand_values[o0 + a]), 1.0, reason)
        self._record_fix(t, a, decision, reason)

    def remove(self, t: int, a: int, reason: dict | None) -> None:
        """Remove candidate ``a`` from token ``t`` (no-op if already inadmissible).

        Mirrors into the working bounds. A resulting singleton is recorded as an
        implied fixing (``decision=False``).  Raises :class:`Contradiction` (kind
        ``'empty_domain'``) instead of removing the last admissible candidate,
        leaving the state unchanged.
        """
        self._remove_cand(int(t), int(a), reason, mirror=True, implied_fix=True)

    def tighten_var(self, i: int, lb: float | None = None, ub: float | None = None,
                    reason: dict | None = None) -> None:
        """Tighten the working bounds of variable ``i`` (typically from propagation).

        Integer bounds are rounded inward with the integrality tolerance
        ``1e-6`` (``ub=2.9999995`` keeps ``3`` and ``ub=0.7`` on a binary means ``0``).
        VAR tokens: candidates outside ``[lb, ub]`` are removed and the bounds snap
        to the remaining admissible values (so ``ub=3`` on domain ``{0, 2, 5}``
        gives ``ub_work = 2``). A resulting singleton is an implied fixing.  GROUP
        variables: a rounded ``ub < 1`` removes the alternative, a rounded
        ``lb > 0`` fixes the token (implied).  Non-token integer variables take the
        rounded bounds, continuous variables the bounds as given.  Loosening is
        ignored.  Raises :class:`Contradiction` if the result would be empty or
        crossed, leaving the state unchanged in that case.
        """
        i = int(i)
        tk = self.tokens
        t = int(tk.var_token[i])
        if t < 0:
            if self.inst.is_int[i]:
                if lb is not None and math.isfinite(lb):
                    lb = math.ceil(lb - _INT_EPS)
                if ub is not None and math.isfinite(ub):
                    ub = math.floor(ub + _INT_EPS)
            if lb is not None and ub is not None and lb > ub + _EPS:
                raise Contradiction(f"crossed bounds [{lb}, {ub}] for variable {i}", kind="bound_crossing",
                                    row=_row_of(reason), var=i, reason=reason)
            if lb is not None:
                self._set_lb(i, float(lb), reason)
            if ub is not None:
                self._set_ub(i, float(ub), reason)
            return
        if tk.kind[t] == VAR_TOKEN:
            o0, o1 = tk.offsets[t], tk.offsets[t + 1]
            D = tk.cand_values[o0:o1]
            admv = self.adm[o0:o1]
            keep = admv.copy()
            if lb is not None:
                keep &= D >= lb - _INT_EPS
            if ub is not None:
                keep &= D <= ub + _INT_EPS
            if not keep.any():
                raise Contradiction(f"bounds [{lb}, {ub}] leave no value for variable {i}", kind="empty_domain",
                                    row=_row_of(reason), token=t, var=i, reason=reason)
            for a in np.nonzero(admv & ~keep)[0]:
                self._remove_cand(t, int(a), reason, mirror=False, implied_fix=False)
            self._sync_var_bounds(i, t, reason, implied_fix=True)
            return
        # GROUP variable (binary): round inward, then mirror into admissibility
        a = int(self._cand_pos[i])
        ub_r = None if ub is None or not math.isfinite(ub) else math.floor(ub + _INT_EPS)
        lb_r = None if lb is None or not math.isfinite(lb) else math.ceil(lb - _INT_EPS)
        if (ub_r is not None and ub_r < 0) or (lb_r is not None and lb_r > 1) \
                or (ub_r is not None and lb_r is not None and lb_r > ub_r):
            raise Contradiction(f"bounds [{lb}, {ub}] leave no value for binary variable {i}",
                                kind="bound_crossing", row=_row_of(reason), token=t, var=i, reason=reason)
        if ub_r is not None and ub_r < 1:
            self._remove_cand(t, a, reason, mirror=True, implied_fix=True)
        if lb_r is not None and lb_r > 0:
            self.fix(t, a, False, reason)

    # -- remask ------------------------------------------------------------
    def remask(self, tokens_to_free: Iterable[int], propagator: "Any | None" = None) -> "PartialState":
        """Fresh state obtained by replaying the kept voluntary decisions only.

        Every decision token not in ``tokens_to_free`` is re-fixed (with reason
        ``{'decision': t}``) in a NEW state which is then propagated to a fixpoint
        with ``propagator`` (a :class:`cgmde.propagate.Propagator`, a default one is
        created if ``None``).  Implied fixings, propagation tightenings and
        heuristic restrictions of ``self`` are all dropped (nothing is deleted
        permanently) and only re-derived if the kept decisions imply them.
        Raises :class:`Contradiction` (kind ``'replay_failed'``, with the evidence
        in ``info['evidence']``) if the replay is contradictory.  ``self`` is not
        modified.
        """
        free = set(np.asarray(list(tokens_to_free), dtype=np.int64).ravel().tolist())
        kept = [int(t) for t in self.decision_tokens() if int(t) not in free]
        new = PartialState(self.inst, self.tokens)
        for t in kept:
            new.fix(t, int(self.fixed[t]), True, {"decision": t})
        if propagator is None:
            from cgmde.propagate import Propagator  # local import: propagate.py imports this module
            propagator = Propagator(self.inst)
        ev = propagator.propagate(new)
        if ev.status == "PRUNE":
            raise Contradiction(f"replaying {len(kept)} kept decisions is contradictory: {ev.reason}",
                                kind="replay_failed", row=ev.info.get("row"),
                                info={"evidence": ev, "kept": kept})
        return new

    # -- introspection -----------------------------------------------------------------
    def state_dict(self) -> dict[str, Any]:
        """Copies of every piece of mutable state (for exact before/after comparison)."""
        return {
            "fixed": self.fixed.copy(), "decision": self.decision.copy(),
            "lb_work": self.lb_work.copy(), "ub_work": self.ub_work.copy(),
            "adm": self.adm.copy(), "n_adm": self.n_adm.copy(),
            "reason_lb": list(self.reason_lb), "reason_ub": list(self.reason_ub),
            "n_restrictions": self._n_restrictions, "trail_len": len(self.trail),
        }

    def check_invariants(self) -> None:
        """Assert every documented invariant (for tests and debugging, raises AssertionError)."""
        tk = self.tokens
        assert np.all(self.lb_work <= self.ub_work), "lb_work > ub_work"
        assert np.all(self.lb_work >= self.inst.lb) and np.all(self.ub_work <= self.inst.ub), "looser than original"
        for t in range(tk.n_tokens):
            o0, o1 = tk.offsets[t], tk.offsets[t + 1]
            admv = self.adm[o0:o1]
            assert admv.sum() == self.n_adm[t] >= 1, f"token {t}: admissible count mismatch"
            if self.fixed[t] >= 0:
                assert self.n_adm[t] == 1 and admv[self.fixed[t]], f"token {t}: fixed but not singleton"
            else:
                assert self.n_adm[t] > 1, f"token {t}: singleton but not fixed"
                assert not self.decision[t], f"token {t}: decision flag on a masked token"
            if tk.kind[t] == VAR_TOKEN:
                i = tk.var[t]
                vals = tk.cand_values[o0:o1][admv]
                assert self.lb_work[i] == vals.min() and self.ub_work[i] == vals.max(), f"token {t}: bounds != hull"
            else:
                g = tk.cand_values[o0:o1]
                assert np.array_equal(admv, self.ub_work[g] > 0.5), f"token {t}: group admissibility mismatch"
                if self.fixed[t] >= 0:
                    assert self.lb_work[g[self.fixed[t]]] >= 0.5, f"token {t}: fixed alternative has lb 0"
                else:
                    assert np.all(self.lb_work[g] < 0.5), f"token {t}: lb=1 but not fixed"
        restr = sum(1 for e in self.trail if e[0] in ("lb", "ub", "adm") and is_restriction_reason(e[4]))
        assert restr == self._n_restrictions, "restriction counter drifted"

    def __repr__(self) -> str:
        return (f"PartialState({self.inst.name!r}, tokens={self.n_tokens}, masked={self.n_masked()}, "
                f"decisions={int(self.decision.sum())}, trail={len(self.trail)})")
