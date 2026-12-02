"""One controlled decoding attempt: a reverse chain with constraint feedback.

``decode_attempt`` runs ONE reverse chain over an instance with a cutoff ``tau``
and immutable initial fixings ``sigma0``:

1. initialise from ``sigma0`` as immutable decisions and propagate. A ``PRUNE``
   returns immediately with its exact scope (a residual proof after learned
   fixings is NOT a proof about the initial task, so the scope matters).
2. walk the inference level grid ``level_grid(cfg.proposal.n_levels, K)``. At
   every level evaluate the denoiser on the current state, choose a reveal
   count, build a block incrementally (propagation-filtered) and
   subject the enlarged state to the JOINT check -- propagation to a fixpoint
   (done by ``try_block``) plus, on ``cfg.lp_schedule``, at most one warm-started
   residual LP per proposed block, charged even when the block is rejected.
3. commit on ``PASS`` / ``UNKNOWN`` (recording each token's commit confidence for
   later remask selection), roll back on ``PRUNE``, halve the block and retry up
   to ``cfg.a_max`` times, then go to COMPLETE.
4. COMPLETE: a fully fixed state is decoded (with continuous recourse from the
   residual LP) and verified on the ORIGINAL instance.
5. on a dead end with ``rollbacks < cfg.r_max``: remask (implicated decisions of
   the scoped PRUNE, else the last accepted block, plus the lowest-confidence
   committed tokens), rebuild the state by replaying the kept decisions
   (``PartialState.remask``) and re-enter the chain at the grid level whose
   ``alpha`` is closest to the current unmasked fraction.

Invariants this module enforces, whatever the model says:

* **soundness** -- every returned ``x`` passed ``inst.verify`` on the ORIGINAL
  instance (with the cutoff when one was given). ``status == PASS`` iff such an
  ``x`` is returned.
* **immutability** -- a ``sigma0`` token is never remasked, never re-decided and
  keeps its value in every state of the attempt.
* **no leakage** -- the denoiser's output on a visible token is never read
  (enforced in :mod:`cgmde.controller.propose`).
* **accounting** -- model, propagation, LP and verification time is
  charged to :class:`~cgmde.utils.budget.Timers` even when the work is thrown
  away, and the absolute ``deadline_s`` (a value on the ``budget.spent()``
  clock) is respected before every expensive call.

No mixed-integer solver is called inside the attempt.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

import numpy as np

from cgmde.config import ControllerConfig
from cgmde.controller.propose import BlockProposal, Proposer, TokenPrediction
from cgmde.diffusion import level_grid
from cgmde.features import StaticFeatures
from cgmde.instance import Instance
from cgmde.propagate import Propagator
from cgmde.solver.lp import ResidualLP
from cgmde.state import Contradiction, PartialState
from cgmde.status import PASS, PRUNE, UNKNOWN, Evidence
from cgmde.utils.budget import Budget, EventLog, Timers

__all__ = ["AttemptResult", "SOURCE_COVER", "SOURCE_MODEL", "SOURCE_NONE", "decode_attempt",
           "select_remask_tokens"]

#: Time (seconds) kept free at the end of an attempt for decoding and verification.
VERIFY_RESERVE = 0.02
#: Safety cap on executed levels, relative to the grid size and the token count.
LEVEL_SAFETY = 8
#: Values of :attr:`AttemptResult.token_source`: who placed a token's LAST proposed fixing.
SOURCE_NONE, SOURCE_MODEL, SOURCE_COVER = 0, 1, 2


# ---------------------------------------------------------------------------
@dataclass
class AttemptResult:
    """Outcome of one :func:`decode_attempt`.

    ``status`` is ``PASS`` (``x`` is a verified solution of the ORIGINAL instance
    meeting ``tau``), ``PRUNE`` (the task as posed -- ``sigma0`` and ``tau`` --
    was refuted. ``evidence`` carries the scope) or ``UNKNOWN`` (nothing was
    established).  ``objective`` is ``inst.objective(x)`` for a ``PASS``.
    ``state`` is the final :class:`~cgmde.state.PartialState` (for inspection and
    tests) and ``commit_confidence`` the per-token probability the proposal gave the
    committed candidate (``NaN`` where none was committed by the model).
    ``token_source`` (int8 per token) says who placed the token in the last
    proposed block that contained it: ``SOURCE_MODEL`` (a model draw),
    ``SOURCE_COVER`` (a cover-aware decision) or ``SOURCE_NONE`` (never proposed:
    masked, implied only, or a ``sigma0`` fixing). It is meaningful only where
    ``state.decision`` is set: a rolled-back block or a remasked token leaves a
    stale entry, which the token's next proposal overwrites, so for the tokens
    that are decisions at the end it is exact.
    """

    status: str
    x: np.ndarray | None
    objective: float | None
    evidence: Evidence
    stats: dict[str, Any] = field(default_factory=dict)
    state: PartialState | None = None
    commit_confidence: np.ndarray | None = None
    token_source: np.ndarray | None = None

    @property
    def ok(self) -> bool:
        return self.status == PASS


def select_remask_tokens(state: PartialState, immutable: np.ndarray, commit_conf: np.ndarray,
                         last_block: Sequence[int], prune: Evidence | None, cfg: ControllerConfig,
                         rng: np.random.Generator) -> list[int]:
    """Tokens to free for the next rebuild, in priority order.

    ``'conflict'``: the voluntary decisions implicated by the scoped ``PRUNE`` if
    there are any, else the last accepted block, plus the
    ``cfg.remask_neighbourhood`` committed tokens with the LOWEST commit
    confidence (the ReMDM-conf analogue).  ``'random'``: a uniform sample of
    committed decisions of the same size.  ``'none'``: nothing.

    Guarantee: an immutable (``sigma0``) token is NEVER returned, and every
    returned token is currently a voluntary decision of `state`.
    """
    if cfg.remask_policy == "none":
        return []
    free_ok = (~immutable) & state.decision
    pool = np.nonzero(free_ok)[0]
    if pool.size == 0:
        return []
    chosen: list[int] = []
    if cfg.remask_policy == "conflict":
        if prune is not None and prune.implicated:
            chosen = [int(t) for t in prune.implicated if free_ok[int(t)]]
        if not chosen:
            chosen = [int(t) for t in last_block if free_ok[int(t)]]
    n_extra = max(0, int(cfg.remask_neighbourhood))
    if cfg.remask_policy == "random" or not chosen:
        k = min(pool.size, max(1, n_extra))
        chosen = [int(t) for t in rng.choice(pool, size=k, replace=False)]
        if cfg.remask_policy == "random":
            return sorted(set(chosen))
    picked = set(chosen)
    if n_extra:
        conf = np.where(np.isfinite(commit_conf[pool]), commit_conf[pool], 1.0)
        n_added = 0
        for t in pool[np.argsort(conf, kind="stable")]:
            if n_added >= n_extra:
                break
            if int(t) not in picked:
                picked.add(int(t))
                n_added += 1
    return sorted(picked)


# ---------------------------------------------------------------------------
class _Attempt:
    """Mutable bookkeeping of one decoding attempt (see :func:`decode_attempt`)."""

    def __init__(self, inst: Instance, static: StaticFeatures, proposer: Proposer, propagator: Propagator,
                 lp: ResidualLP | None, cfg: ControllerConfig,
                 sigma0: Mapping[int, int], tau: float | None, budget: Budget, deadline_s: float,
                 rng: np.random.Generator, timers: Timers, events: EventLog | None, K: int):
        self.inst = inst
        self.static = static
        self.tokens = static.tokens
        self.proposer = proposer
        self.propagator = propagator
        self.lp = lp
        self.cfg = cfg
        self.sigma0 = {int(t): int(a) for t, a in dict(sigma0 or {}).items()}
        self.tau = None if tau is None or not math.isfinite(float(tau)) else float(tau)
        self.budget = budget
        self.deadline_s = float(deadline_s)
        self.rng = rng
        self.timers = timers
        self.events = events
        self.K = int(K)
        self.T = int(static.n_tokens)
        self.t0 = budget.spent()
        self.immutable = np.zeros(self.T, dtype=bool)
        self.commit_conf = np.full(self.T, np.nan, dtype=np.float64)
        self.token_source = np.zeros(self.T, dtype=np.int8)       # SOURCE_* (AttemptResult)
        self.state: PartialState | None = None
        self.last_block: list[int] = []
        self.last_prune: Evidence | None = None
        self.n_blocks_proposed = 0
        #: Non-empty proposed blocks: the clock of `lp_schedule='periodic'` and of
        #: `lp_witness_period` (an empty proposal never reaches the LP, so it must not use up a turn).
        self.n_blocks_nonempty = 0
        #: Set by an LP PRUNE under a periodic schedule: every following block is LP-checked until
        #: one survives. Otherwise the halved retry of a pruned block would be committed unchecked,
        #: and the prune would only shrink one block while the cause sat in the earlier unchecked ones.
        self._lp_owed = False
        self.adm_at_last_lp: float | None = None
        self.stats: dict[str, Any] = {
            "levels": 0, "model_calls": 0, "cache_hits": 0, "blocks_accepted": 0, "blocks_rejected": 0,
            "lp_checks": 0, "lp_prunes": 0, "lp_passes": 0, "prop_prunes": 0, "rollbacks": 0,
            "cover_decisions": 0,
            "remasked_tokens": 0, "n_fixed_by_model": 0, "raw_decoded_feasible": None,
            "n_revealed_by_model": 0, "max_block_size": 0, "n_free0": 0,
            "solution_source": None, "wall": 0.0,
        }
        self._model0 = (proposer.model_calls, proposer.cache_hits)

    # -- time -------------------------------------------------------------------
    def left(self) -> float:
        """Seconds left before the attempt's absolute deadline (never negative)."""
        return max(0.0, min(self.deadline_s - self.budget.spent(), self.budget.left()))

    def has_time(self, reserve: float = VERIFY_RESERVE) -> bool:
        return self.left() > reserve

    def log(self, name: str, **payload: Any) -> None:
        if self.events is not None:
            self.events.log(name, **payload)

    # -- finishing ---------------------------------------------------------------
    def finish(self, status: str, x: np.ndarray | None, obj: float | None, ev: Evidence) -> AttemptResult:
        st = self.proposer
        self.stats["model_calls"] = st.model_calls - self._model0[0]
        self.stats["cache_hits"] = st.cache_hits - self._model0[1]
        self.stats["wall"] = self.budget.spent() - self.t0
        if self.state is not None:
            self.stats["n_masked_end"] = int(self.state.n_masked())
        return AttemptResult(status=status, x=x, objective=obj, evidence=ev, stats=self.stats,
                             state=self.state, commit_confidence=self.commit_conf.copy(),
                             token_source=self.token_source.copy())

    # -- initialisation ------------------------------------------------------------
    def initialise(self) -> Evidence:
        """Apply ``sigma0`` as immutable decisions and propagate to a fixpoint."""
        state = PartialState(self.inst, self.tokens)
        try:
            for t in sorted(self.sigma0):
                a = self.sigma0[t]
                state.fix(t, a, True, {"decision": t, "sigma0": True})
                self.immutable[t] = True
        except Contradiction as exc:
            self.state = state
            return Evidence(PRUNE, reason=f"sigma0_{exc.kind}", cutoff=self.tau,
                            restricted_domains=state.restricted_domains,
                            n_fixed=int(np.count_nonzero(state.fixed >= 0)),
                            info={"message": str(exc), "token": exc.token, "var": exc.var})
        self.state = state
        with self.timers.track("prop"):
            ev = self.propagator.propagate(state)
        if ev.status == PRUNE:
            self.stats["prop_prunes"] += 1
        return ev

    # -- the reverse chain ------------------------------------------------------------
    def reverse_chain(self, start_level: int, grid: np.ndarray) -> AttemptResult | None:
        """Run reverse levels from `start_level` until COMPLETE. A verified solution
        found by the LP witness path returns an :class:`AttemptResult` immediately."""
        state = self.state
        assert state is not None
        n_levels = int(grid.size) - 1
        s = int(start_level)
        max_levels = n_levels + self.T + LEVEL_SAFETY
        executed = 0
        while state.n_masked() > 0 and self.has_time() and executed < max_levels:
            k, l = int(grid[s]), int(grid[s + 1])
            pred = self.proposer.predict([state])[0]
            self.stats["levels"] += 1
            executed += 1
            n_reveal = self.proposer.reveal_count(state.n_masked(), k, l, self.rng)
            accepted = False
            for _attempt in range(max(1, int(self.cfg.a_max))):
                if n_reveal < 1 or not self.has_time():
                    break
                res, accepted = self.propose_once(pred, n_reveal)
                if res is not None:
                    return res
                if accepted:
                    break
                n_reveal //= 2
            if not accepted:
                self.log("level_stalled", level=s, k=k, masked=int(state.n_masked()))
                break
            s = min(s + 1, n_levels - 1)      # the last grid step (l = 0) is repeated until done
        return None

    def propose_once(self, pred: TokenPrediction, n_reveal: int) -> tuple[AttemptResult | None, bool]:
        """Build one block, run the joint check and commit or roll back.

        Returns ``(result, accepted)``: `result` is not ``None`` only when an LP
        witness ended the attempt with a verified solution.
        """
        state = self.state
        assert state is not None
        bp: BlockProposal = self.proposer.build_block(pred, state, self.propagator, n_reveal, self.rng)
        self.n_blocks_proposed += 1
        self.stats["prop_prunes"] += bp.prop_prunes
        if not bp.block:
            self.stats["blocks_rejected"] += 1
            self.last_prune = bp.evidence if bp.evidence is not None and bp.evidence.status == PRUNE else None
            state.rollback(bp.mark)
            return None, False

        self.n_blocks_nonempty += 1
        # provenance, recorded BEFORE the LP check: an accepted LP witness returns from here without
        # reaching the commit below, and its last block's tokens are decisions of the final state
        src = self.token_source
        src[np.asarray([t for t, _ in bp.block], dtype=np.int64)] = SOURCE_MODEL
        cover_toks = getattr(bp, "cover_tokens", ())
        if cover_toks:
            src[np.asarray(cover_toks, dtype=np.int64)] = SOURCE_COVER
        ev_lp = self.lp_check(state)
        if ev_lp is not None:
            self._lp_owed = ev_lp.status == PRUNE
            if ev_lp.status == PASS and ev_lp.witness is not None:
                self.stats["lp_passes"] += 1
                # An integral residual relaxation may only END the attempt once the CHAIN has
                # fixed at least `lp_witness_min_fixed_frac` of the tokens itself. Without this
                # the LP can pre-empt the reverse process early, and the chain then decodes little
                # itself. Pruning is unaffected: the PRUNE branch below still runs on every block.
                # The guard reads `state.decision`. `state.fixed` also counts propagation-IMPLIED
                # fixings, and propagation can be strong enough that a few commitments imply the
                # rest, so `n_fixed / T` reaches 1.0 early and a guard keyed on it would not fire.
                # These two are the state at the attempt's LAST integral-LP event, accepted OR
                # declined (overwritten each time). Sigma0 copies count as decisions. They are not
                # "the values at an accepted witness".
                n_fixed = int(np.count_nonzero(state.fixed >= 0))
                n_dec = int(state.decision.sum())
                self.stats["lp_witness_n_fixed"] = n_fixed
                self.stats["lp_witness_n_decisions"] = n_dec
                min_frac = float(getattr(self.cfg, "lp_witness_min_fixed_frac", 0.0))
                period = max(1, int(getattr(self.cfg, "lp_witness_period", 1)))
                if self.T and (n_dec / self.T) + 1e-12 >= min_frac \
                        and self.n_blocks_nonempty % period == 0:
                    res = self.accept_witness(ev_lp.witness, ev_lp, source="lp_witness")
                    if res is not None:
                        return res, True
                else:
                    self.stats["lp_witness_declined"] = self.stats.get("lp_witness_declined", 0) + 1
            elif ev_lp.status == PRUNE:
                self.stats["lp_prunes"] += 1
                self.stats["blocks_rejected"] += 1
                self.last_prune = ev_lp
                self.log("lp_prune", reason=ev_lp.reason, bound=ev_lp.bound)
                state.rollback(bp.mark)
                return None, False

        # commit ------------------------------------------------------------------
        for (t, _a), c in zip(bp.block, bp.confidences):
            self.commit_conf[t] = float(c)
        self.last_block = [int(t) for t, _ in bp.block]
        self.stats["blocks_accepted"] += 1
        n_cover = int(getattr(bp, "n_cover", 0))
        self.stats["cover_decisions"] += n_cover          # counted only when committed
        self.stats["n_revealed_by_model"] += len(bp.block) - n_cover
        self.stats["max_block_size"] = max(self.stats["max_block_size"], len(bp.block))
        self.log("block_committed", size=len(bp.block), masked=int(state.n_masked()))
        return None, True

    def lp_due(self) -> bool:
        """Whether the residual LP is scheduled for the block just proposed (``cfg.lp_schedule``).

        ``cfg.joint_check = False`` switches the LP part of the joint
        check off as well. The propagation part is inseparable from applying a
        block through ``try_block`` and is what keeps the state sound, so it is
        never disabled.
        """
        sch = self.cfg.lp_schedule
        if sch == "never" or self.lp is None or not self.cfg.joint_check:
            return False
        if sch == "every_block":
            return True
        if sch == "every_4":
            return self.n_blocks_proposed % 4 == 0
        if sch == "periodic":
            return self._lp_owed or self.n_blocks_nonempty % max(1, int(self.cfg.lp_period)) == 0
        # on_reduction: at least `lp_reduction_threshold` of the admissible candidates gone
        state = self.state
        assert state is not None
        total = float(state.n_adm.sum())
        if self.adm_at_last_lp is None:
            return True
        ref = max(1.0, self.adm_at_last_lp)
        return (ref - total) / ref >= float(self.cfg.lp_reduction_threshold)

    def lp_check(self, state: PartialState) -> Evidence | None:
        """At most one residual LP per proposed block, charged even on rejection."""
        if not self.lp_due() or not self.has_time():
            return None
        tl = max(0.01, min(float(self.cfg.lp_time_limit), self.left()))
        with self.timers.track("lp"):
            ev = self.lp.check(state.lb_work, state.ub_work, self.tau, tl,
                               n_fixed=int(np.count_nonzero(state.fixed >= 0)),
                               restricted_domains=bool(state.restricted_domains))
        self.stats["lp_checks"] += 1
        self.adm_at_last_lp = float(state.n_adm.sum())
        return ev

    # -- completion ------------------------------------------------------------------
    def accept_witness(self, x: np.ndarray, ev: Evidence, source: str) -> AttemptResult | None:
        """Verify `x` on the ORIGINAL instance and, if it holds, finish with ``PASS``."""
        xv = np.asarray(x, dtype=np.float64)
        with self.timers.track("verify"):
            ok, info = self.inst.verify(xv, tau=self.tau)
        if not ok:
            self.log("witness_rejected", source=source, reason=info.get("reason"))
            return None
        obj = float(info["objective"])
        self.stats["solution_source"] = source
        self.log("attempt_solution", source=source, objective=obj)
        out = Evidence(PASS, reason=f"verified_{source}", cutoff=self.tau,
                       restricted_domains=ev.restricted_domains if ev is not None else False,
                       n_fixed=self.T, witness=xv, tolerance_based=True,
                       info={"source": source, "objective": obj})
        return self.finish(PASS, xv, obj, out)

    def complete(self) -> AttemptResult | None:
        """COMPLETE: decode a fully fixed state."""
        state = self.state
        assert state is not None
        self.stats["n_fixed_by_model"] = int(np.count_nonzero(state.fixed >= 0))
        if state.all_fixed():
            return self.decode_full()
        return None

    def decode_full(self) -> AttemptResult | None:
        """Decode the fully fixed state (continuous recourse from the residual LP) and verify."""
        state = self.state
        assert state is not None
        x, _ = state.partial_vector()                       # TokenSpec.decode of every token
        lp_pruned = False
        if self.inst.cont_idx.size and self.lp is not None and self.has_time():
            tl = max(0.01, min(float(self.cfg.lp_time_limit), self.left()))
            with self.timers.track("lp"):
                ev = self.lp.check(state.lb_work, state.ub_work, self.tau, tl,
                                   n_fixed=self.T, restricted_domains=bool(state.restricted_domains))
            self.stats["lp_checks"] += 1
            if ev.status == PASS and ev.witness is not None:
                self.stats["lp_passes"] += 1
                x = np.asarray(ev.witness, dtype=np.float64)
            elif ev.status == PRUNE:
                self.stats["lp_prunes"] += 1
                self.last_prune = ev
                lp_pruned = True                            # no recourse meeting tau exists
            elif self.lp.x is not None:
                cc = self.inst.cont_idx
                x = x.copy()
                x[cc] = np.asarray(self.lp.x, dtype=np.float64)[cc]
        with self.timers.track("verify"):
            feasible, info = self.inst.verify(x)            # feasibility WITHOUT the cutoff
        self.stats["raw_decoded_feasible"] = bool(feasible)
        if lp_pruned:
            return None
        if not feasible:
            self.last_prune = Evidence(PRUNE, reason="decoded_infeasible", cutoff=self.tau,
                                       restricted_domains=bool(state.restricted_domains), n_fixed=self.T,
                                       implicated=[int(t) for t in state.decision_tokens()
                                                   if not self.immutable[t]],
                                       info={"reason_verify": info.get("reason")})
            return None
        obj = float(info["objective"])
        if self.tau is not None and not (obj <= self.tau + 1e-6 * max(1.0, abs(self.tau))):
            self.last_prune = Evidence(PRUNE, reason="decoded_above_cutoff", cutoff=self.tau,
                                       restricted_domains=bool(state.restricted_domains), n_fixed=self.T,
                                       implicated=[int(t) for t in state.decision_tokens()
                                                   if not self.immutable[t]],
                                       info={"objective": obj})
            self.log("decoded_above_cutoff", objective=obj, cutoff=self.tau)
            return None
        self.stats["solution_source"] = "decoded"
        out = Evidence(PASS, reason="verified_decoded", cutoff=self.tau,
                       restricted_domains=bool(state.restricted_domains), n_fixed=self.T,
                       witness=x, info={"source": "decoded", "objective": obj})
        self.log("attempt_solution", source="decoded", objective=obj)
        return self.finish(PASS, x, obj, out)

    # -- recovery ------------------------------------------------------------------
    def remask(self, grid: np.ndarray) -> int | None:
        """Free a set of committed tokens and rebuild the state. Returns the grid level
        to continue at, or ``None`` if no rebuild was possible."""
        state = self.state
        assert state is not None
        freed = select_remask_tokens(state, self.immutable, self.commit_conf, self.last_block,
                                     self.last_prune, self.cfg, self.rng)
        if not freed:
            return None
        assert not bool(self.immutable[np.asarray(freed, dtype=np.int64)].any()), \
            "sigma0 tokens must never be remasked"
        try:
            with self.timers.track("prop"):
                new_state = state.remask(freed, self.propagator)
        except Contradiction:
            return None
        self.state = new_state
        self.commit_conf[np.asarray(freed, dtype=np.int64)] = np.nan
        self.stats["rollbacks"] += 1
        self.stats["remasked_tokens"] += len(freed)
        self.last_block = []
        self.last_prune = None
        self.log("remask", n_freed=len(freed), masked=int(new_state.n_masked()))
        return self.level_for_state(grid, new_state)

    def level_for_state(self, grid: np.ndarray, state: PartialState) -> int:
        """Grid index whose ``alpha(k) = 1 - k/K`` is closest to the unmasked fraction."""
        n_levels = int(grid.size) - 1
        unmasked = 1.0 - float(state.mask_fraction())
        alpha = 1.0 - grid.astype(np.float64) / float(self.K)
        s = int(np.argmin(np.abs(alpha - unmasked)))
        return int(min(max(s, 0), n_levels - 1))

    # -- driver ------------------------------------------------------------------------
    def run(self) -> AttemptResult:
        ev0 = self.initialise()
        state = self.state
        assert state is not None
        self.stats["n_free0"] = int(state.n_masked())
        if ev0.status == PRUNE:
            self.log("attempt_pruned", reason=ev0.reason)
            return self.finish(PRUNE, None, None, ev0)
        if ev0.status == PASS and ev0.witness is not None:
            res = self.accept_witness(ev0.witness, ev0, source="root_propagation")
            if res is not None:
                return res

        grid = level_grid(int(self.cfg.proposal.n_levels), self.K, self.cfg.proposal.allocation)
        s = 0
        # `entry_level = "matched"`: an attempt that starts with tokens already fixed (sigma0, plus
        # whatever propagation implied) enters the grid where alpha matches the unmasked fraction,
        # instead of at the fully-masked level 0 (see ControllerConfig).
        if getattr(self.cfg, "entry_level", "top") == "matched" and state.n_masked() < self.T:
            s = self.level_for_state(grid, state)
        last_ev: Evidence = ev0
        while True:
            res = self.reverse_chain(s, grid)
            if res is not None:
                return res
            res = self.complete()
            if res is not None:
                return res
            if self.last_prune is not None:
                last_ev = self.last_prune
            if self.stats["rollbacks"] >= int(self.cfg.r_max) or not self.has_time() \
                    or self.cfg.remask_policy == "none":
                break
            nxt = self.remask(grid)
            if nxt is None:
                break
            s = nxt

        ev = Evidence(UNKNOWN, reason="attempt_exhausted", cutoff=self.tau,
                      restricted_domains=bool(self.state.restricted_domains) if self.state else False,
                      n_fixed=int(np.count_nonzero(self.state.fixed >= 0)) if self.state else 0,
                      info={"last_evidence": last_ev.reason, "rollbacks": self.stats["rollbacks"],
                            "n_masked": int(self.state.n_masked()) if self.state else 0})
        return self.finish(UNKNOWN, None, None, ev)


# ---------------------------------------------------------------------------
def decode_attempt(inst: Instance, static: StaticFeatures, proposer: Proposer, propagator: Propagator,
                   lp: ResidualLP | None, cfg: ControllerConfig,
                   sigma0: Mapping[int, int] | None, tau: float | None, budget: Budget,
                   deadline_s: float, rng: np.random.Generator, timers: Timers,
                   events: EventLog | None = None, *, K: int = 64) -> AttemptResult:
    """One controlled decoding attempt.

    `sigma0` maps token index -> candidate index and is applied as IMMUTABLE
    voluntary decisions: remasking never frees those tokens and no block ever
    re-decides them.  `tau` is the cutoff (``None`` = ``+inf``). Every returned
    solution satisfies ``inst.verify(x, tau)`` on the ORIGINAL instance.
    `deadline_s` is ABSOLUTE on the ``budget.spent()`` clock: the attempt makes no
    expensive call after it.  `K` is the diffusion grid the inference levels live on.

    Returns an :class:`AttemptResult` whose ``stats`` always carry ``levels``,
    ``model_calls``, ``cache_hits``, ``blocks_accepted``, ``blocks_rejected``,
    ``lp_checks``, ``lp_prunes``, ``lp_passes``, ``prop_prunes``, ``rollbacks``,
    ``remasked_tokens``, ``n_fixed_by_model``, ``raw_decoded_feasible`` and
    ``wall``.  ``status == PASS`` iff ``x`` is a verified solution. ``PRUNE`` is
    scoped to the task as posed (``sigma0``, ``tau``, working domains) and is
    never a statement about the original instance unless ``sigma0`` is empty,
    ``tau`` is ``None`` and no heuristic restriction was active.
    """
    return _Attempt(inst, static, proposer, propagator, lp, cfg, sigma0 or {}, tau,
                    budget, deadline_s, rng, timers, events, K).run()
