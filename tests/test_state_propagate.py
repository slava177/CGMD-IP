"""Tests for cgmde.state (PartialState) and cgmde.propagate (Propagator).

Hand-made propagator cases, the three-jobs matching example and a randomized brute-force
soundness test.
Everything is tiny and deterministic (fixed seeds, explicit rngs).
"""
from __future__ import annotations

import numpy as np
import pytest

from conflict_gen import ConflictParams, gen_conflict
from cgmde.instance import GROUP_TOKEN, VAR_TOKEN, Instance
from cgmde.propagate import Contradiction, Propagator, changed_vars
from cgmde.state import PartialState
from cgmde.state import Contradiction as StateContradiction
from cgmde.status import PASS, PRUNE, UNKNOWN


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def _dicts_equal(d0: dict, d1: dict) -> bool:
    if d0.keys() != d1.keys():
        return False
    for k in d0:
        a, b = d0[k], d1[k]
        if isinstance(a, np.ndarray):
            if a.dtype != b.dtype or a.shape != b.shape or not np.array_equal(a, b):
                return False
        elif a != b:
            return False
    return True


def _binaries(name, rows, n):
    return Instance.from_rows(name, rows, c=np.ones(n))


def _three_jobs():
    """Three jobs A, B, C with machine domains {1,2}, {1,2}, {2,3} as
    one-hot GROUP tokens (vars: yA1=0, yA2=1, yB1=2, yB2=3, yC2=4, yC3=5) and one
    capacity row per machine (machine 3 has a single candidate, so no row)."""
    rows = [({0: 1, 1: 1}, "==", 1), ({2: 1, 3: 1}, "==", 1), ({4: 1, 5: 1}, "==", 1),
            ({0: 1, 2: 1}, "<=", 1),              # machine 1: A1 + B1 <= 1
            ({1: 1, 3: 1, 4: 1}, "<=", 1)]        # machine 2: A2 + B2 + C2 <= 1
    return Instance.from_rows("three_jobs", rows, c=np.ones(6),
                              groups=[np.array([0, 1]), np.array([2, 3]), np.array([4, 5])])


def _hall_violation():
    """Three jobs, two machines: every domain {1,2}. No transversal exists but no
    domain is empty (a Hall violation of size 3)."""
    rows = [({0: 1, 1: 1}, "==", 1), ({2: 1, 3: 1}, "==", 1), ({4: 1, 5: 1}, "==", 1),
            ({0: 1, 2: 1, 4: 1}, "<=", 1), ({1: 1, 3: 1, 5: 1}, "<=", 1)]
    return Instance.from_rows("hall", rows, c=np.ones(6),
                              groups=[np.array([0, 1]), np.array([2, 3]), np.array([4, 5])])


# ---------------------------------------------------------------------------
# PartialState
# ---------------------------------------------------------------------------
def test_state_construction_and_mirroring():
    rows = [({0: 1, 1: 1, 2: 1}, "==", 1), ({3: 2}, "<=", 6)]
    inst = Instance.from_rows("mix", rows, c=[1, 1, 1, 1], lb=[0, 0, 0, 0], ub=[1, 0, 1, 5],
                              domains=[None, None, None, np.array([0, 2, 5])],
                              groups=[np.array([0, 1, 2])])
    s = PartialState(inst)
    s.check_invariants()
    tk = s.tokens
    assert tk.kind.tolist() == [GROUP_TOKEN, VAR_TOKEN]
    # original ub == 0 of a group variable excludes the alternative from the start
    assert s.admissible(0).tolist() == [True, False, True]
    assert s.n_admissible(0) == 2 and s.fixed[0] == -1
    # VAR token bounds start at the domain hull. Nothing on the trail after construction
    assert s.lb_work[3] == 0 and s.ub_work[3] == 5 and s.snapshot() == 0
    assert s.mask_fraction() == 1.0 and s.masked_tokens().tolist() == [0, 1]
    assert not s.restricted_domains

    # fixing a group token: chosen variable -> 1, the others -> 0
    s.fix(0, 2, True, {"decision": 0})
    assert s.lb_work[2] == 1 and s.ub_work[2] == 1 and s.ub_work[0] == 0 and s.ub_work[1] == 0
    assert s.fixed[0] == 2 and s.decision[0] and s.decision_tokens().tolist() == [0]
    assert s.mask_fraction() == 0.5
    x, masked = s.partial_vector()
    assert x.tolist() == [0, 0, 1, 0] and masked.tolist() == [False, True]
    x2, _ = s.partial_vector(np.array([9.0, 9.0, 9.0, 9.0]))
    assert x2.tolist() == [0, 0, 1, 9]
    # re-fixing the same candidate is a no-op. Another candidate is a contradiction
    mark = s.snapshot()
    s.fix(0, 2, True, {"decision": 0})
    assert s.snapshot() == mark
    with pytest.raises(Contradiction) as ei:
        s.fix(0, 0, True, {"decision": 0})
    assert ei.value.kind == "inadmissible_candidate"
    s.check_invariants()

    # tighten_var on a gapped VAR token snaps to the admissible hull and rounds inward
    s.tighten_var(3, ub=2.9999995, reason={"row": 1})
    assert s.admissible(1).tolist() == [True, True, False] and s.ub_work[3] == 2
    s.tighten_var(3, lb=0.3, reason={"row": 1})          # ceil -> 1 -> only {2} left -> implied fix
    assert s.fixed[1] == 0 + 1 and not s.decision[1] and s.lb_work[3] == 2 and s.ub_work[3] == 2
    s.check_invariants()


def test_state_remove_last_candidate_raises_without_mutation():
    inst = _binaries("b", [({0: 1, 1: 1}, "<=", 1)], 2)
    s = PartialState(inst)
    s.remove(0, 1, {"heuristic": "topk"})
    assert s.restricted_domains and s.fixed[0] == 0 and not s.decision[0]
    before = s.state_dict()
    with pytest.raises(Contradiction) as ei:
        s.remove(0, 0, {"row": 0})
    assert ei.value.kind == "empty_domain" and ei.value.row == 0 and ei.value.token == 0
    assert _dicts_equal(before, s.state_dict())
    s.check_invariants()
    # a tighten_var that would empty a domain also leaves the state untouched
    with pytest.raises(Contradiction):
        s.tighten_var(0, lb=1.0, reason={"row": 0})
    assert _dicts_equal(before, s.state_dict())


def test_state_group_variable_bounds_round_inward():
    inst = Instance.from_rows("g", [({0: 1, 1: 1, 2: 1}, "==", 1)], c=[1, 1, 1], groups=[np.arange(3)])
    s = PartialState(inst)
    s.tighten_var(0, ub=0.7, reason={"row": 0})          # a binary <= 0.7 means 0
    assert s.admissible(0).tolist() == [False, True, True] and s.ub_work[0] == 0
    s.tighten_var(1, lb=0.3, reason={"row": 0})          # a binary >= 0.3 means 1 -> implied fix
    assert s.fixed[0] == 1 and not s.decision[0] and s.ub_work[2] == 0 and s.lb_work[1] == 1
    s.check_invariants()
    with pytest.raises(Contradiction):
        s.tighten_var(1, ub=0.2, reason={"row": 0})
    s.check_invariants()


def test_state_snapshot_rollback_is_exact():
    inst = _three_jobs()
    s = PartialState(inst)
    d0 = s.state_dict()
    m0 = s.snapshot()
    s.fix(0, 0, True, {"decision": 0})
    s.remove(1, 1, {"row": 4})
    s.tighten_var(4, ub=0.0, reason={"row": 4})
    d1 = s.state_dict()
    m1 = s.snapshot()
    assert not _dicts_equal(d0, d1) and d1["trail_len"] > 0
    s.fix(2, 1, True, {"decision": 2, "block": 7})
    s.rollback(m1)
    assert _dicts_equal(d1, s.state_dict())
    s.rollback(m0)
    assert _dicts_equal(d0, s.state_dict())
    s.check_invariants()
    with pytest.raises(ValueError):
        s.rollback(5)


def test_contradiction_class_is_shared():
    assert Contradiction is StateContradiction


# ---------------------------------------------------------------------------
# Propagator: hand-made cases
# ---------------------------------------------------------------------------
def test_joint_incompatibility():
    """z1 + z2 = 1: each zero alone extends (the other is forced to 1, a verified
    PASS witness). The joint zero block is PRUNEd with both decisions implicated."""
    inst = _binaries("pair", [({0: 1, 1: 1}, "==", 1)], 2)
    p, s = Propagator(inst), PartialState(inst)
    for t in (0, 1):
        ev, mark = p.try_block(s, [(t, 0)])
        assert ev.status == PASS and ev.witness is not None
        assert inst.verify(ev.witness)[0] and s.fixed[1 - t] == 1 and not s.decision[1 - t]
        s.rollback(mark)
    ev, mark = p.try_block(s, [(0, 0), (1, 0)])
    assert ev.status == PRUNE and ev.reason == "row_contradiction"
    assert ev.implicated == [0, 1] and ev.info["row"] == 0 and not ev.restricted_domains
    assert ev.tolerance_based and ev.n_fixed == 2
    s.rollback(mark)
    assert s.mask_fraction() == 1.0
    s.check_invariants()


def test_signed_coefficients():
    """z1 - z2 <= 0 with z1 = 1 stays possible (UNKNOWN) and forces z2 >= 1. A
    third uncommitted variable keeps the state partial."""
    inst = _binaries("signed", [({0: 1, 1: -1}, "<=", 0), ({1: 1, 2: 1}, "<=", 2)], 3)
    p, s = Propagator(inst), PartialState(inst)
    ev, mark = p.try_block(s, [(0, 1)])
    assert ev.status == UNKNOWN and ev.reason == "fixpoint"
    assert s.lb_work[1] == 1 and s.fixed[1] == 1 and not s.decision[1]
    assert s.fixed[2] == -1 and s.lb_work[2] == 0 and s.ub_work[2] == 1
    assert s.reason_lb[1] == {"row": 0}
    # the only completion (1, 1, *) is feasible: committing z3 gives a verified PASS
    ev2, _ = p.try_block(s, [(2, 0)])
    assert ev2.status == PASS and inst.verify(ev2.witness)[0]


def test_rollback_restores_every_implication():
    inst = _three_jobs()
    p, s = Propagator(inst), PartialState(inst)
    assert p.propagate(s).status == UNKNOWN
    d0 = s.state_dict()
    ev, mark = p.try_block(s, [(0, 1)])          # A = 2 -> B2, C2 removed -> B = 1, C = 3 implied
    assert ev.status == PASS and ev.witness.tolist() == [0, 1, 1, 0, 0, 1]
    assert s.fixed.tolist() == [1, 0, 1] and s.decision.tolist() == [True, False, False]
    assert s.ub_work[3] == 0 and s.lb_work[2] == 1 and s.lb_work[5] == 1
    assert not _dicts_equal(d0, s.state_dict())
    s.rollback(mark)
    assert _dicts_equal(d0, s.state_dict())
    assert s.fixed.tolist() == [-1, -1, -1] and s.ub_work.tolist() == [1.0] * 6
    s.check_invariants()


def test_restricted_domains_scope():
    """A contradiction after a heuristic candidate removal is scoped
    (restricted_domains=True). With the original domains the same block passes."""
    inst = _binaries("restricted", [({0: 1, 1: 1}, ">=", 1), ({1: 1, 2: 1}, "<=", 2)], 3)
    p, s = Propagator(inst), PartialState(inst)
    m0 = s.snapshot()
    s.remove(1, 1, {"heuristic": "topk"})       # z2 in {0}: implied fixing with a heuristic reason
    assert s.restricted_domains and s.fixed[1] == 0
    ev, mark = p.try_block(s, [(0, 0)])
    assert ev.status == PRUNE and ev.restricted_domains and ev.implicated == [0]
    s.rollback(m0)
    assert not s.restricted_domains
    ev, mark = p.try_block(s, [(0, 0)])
    assert ev.status == UNKNOWN and not ev.restricted_domains and s.fixed[1] == 1


def test_three_jobs_example():
    """Committing C=2 leaves A and B with domain {1} each, and neither domain is
    empty. Nevertheless fixpoint
    propagation with singleton fixing DOES detect the failure on
    the natural linear model, because the implied fixings A=1 and B=1 feed the
    machine-1 capacity row.  So the block C=2 is PRUNEd right away with C as the
    only implicated decision (documented behaviour, the genuinely undetectable
    situation is the Hall violation in the next test)."""
    inst = _three_jobs()
    p, s = Propagator(inst), PartialState(inst)
    assert p.propagate(s).status == UNKNOWN
    ev, mark = p.try_block(s, [(2, 0)])
    assert ev.status == PRUNE and ev.reason == "row_contradiction" and ev.info["row"] == 3
    assert ev.implicated == [2]
    s.rollback(mark)
    # the feasible assignment (A, B, C) = (1, 2, 3) is accepted with a verified witness
    ev, mark = p.try_block(s, [(0, 0), (1, 1), (2, 1)])
    assert ev.status == PASS and ev.witness.tolist() == [1, 0, 0, 1, 0, 1]
    s.rollback(mark)
    # committing A=1 alone forces B=2 (machine 1) and then C=3 (machine 2): a PASS
    # with the witness (1, 2, 3). The later block C=2 names a candidate the A=1
    # chain has ruled out, so it is rejected in the scope of that block with A implicated
    ev, mark = p.try_block(s, [(0, 0)])
    assert ev.status == PASS and s.fixed.tolist() == [0, 1, 1] and s.decision.tolist() == [True, False, False]
    ev2, mark2 = p.try_block(s, [(2, 0)])
    assert ev2.status == PRUNE and ev2.reason == "inadmissible_candidate" and ev2.implicated == [0]
    assert mark2 == s.snapshot()


def test_hall_violation_is_not_detected_then_prunes_after_a_decision():
    """Propagation is a necessary-condition check: three jobs on
    two machines leave every domain non-empty (UNKNOWN, a matching check would
    reject). After committing A=1 the forced B=2, C=2 collide and it PRUNEs."""
    inst = _hall_violation()
    p, s = Propagator(inst), PartialState(inst)
    ev = p.propagate(s)
    assert ev.status == UNKNOWN and all(s.n_admissible(t) == 2 for t in range(3))
    ev, mark = p.try_block(s, [(0, 0)])
    assert ev.status == PRUNE and ev.implicated == [0] and ev.info["row"] == 4


# ---------------------------------------------------------------------------
# Propagator: bound semantics
# ---------------------------------------------------------------------------
def test_gapped_domain_loses_only_the_excluded_value():
    inst = Instance.from_rows("gap", [({0: 2}, "<=", 6)], c=[1.0], lb=[0], ub=[5], domains=[np.array([0, 2, 5])])
    p, s = Propagator(inst), PartialState(inst)
    ev = p.propagate(s)
    assert ev.status == UNKNOWN and ev.info["n_tightened"] == 1
    assert s.admissible(0).tolist() == [True, True, False]
    assert s.lb_work[0] == 0 and s.ub_work[0] == 2 and s.fixed[0] == -1
    assert s.reason_ub[0] == {"row": 0}


def test_ge_and_eq_rows_with_negative_coefficients():
    # -2 x + 3 y >= 1 (binaries): y must be 1, x stays free. -z + 2 w == 1 on {0..3} x {0..2}
    inst = Instance.from_rows("neg", [({0: -2, 1: 3}, ">=", 1), ({2: -1, 3: 2}, "==", 1)], c=np.ones(4),
                              lb=[0, 0, 0, 0], ub=[1, 1, 3, 2], domains=[None, None, np.arange(4), np.arange(3)])
    p, s = Propagator(inst), PartialState(inst)
    ev = p.propagate(s)
    assert ev.status == UNKNOWN
    assert s.fixed[1] == 1 and not s.decision[1] and s.fixed[0] == -1
    # feasible pairs of the equality are (z, w) in {(1, 1), (3, 2)}: hull [1, 3] x [1, 2]
    assert s.admissible(2).tolist() == [False, True, True, True]
    assert s.admissible(3).tolist() == [False, True, True]
    # x = 1 keeps the GE row satisfiable (-2 + 3 = 1 >= 1). Z, w stay open
    ev, mark = p.try_block(s, [(0, 1)])
    assert ev.status == UNKNOWN and s.fixed[2] == -1
    s.rollback(mark)
    # the equality propagates through its negative coefficient in both directions
    ev, mark = p.try_block(s, [(2, 1)])                    # z = 1 -> 2 w = 2 -> w = 1
    assert ev.status == UNKNOWN and s.fixed[3] == 1
    s.rollback(mark)
    ev, mark = p.try_block(s, [(3, 2)])                    # w = 2 -> z = 4 - 1 = 3
    assert ev.status == UNKNOWN and s.fixed[2] == 3
    s.rollback(mark)
    # y = 0 was ruled out at the root (GE row), so a block naming it is rejected
    ev, mark = p.try_block(s, [(0, 1), (1, 0)])
    assert ev.status == PRUNE and ev.reason == "inadmissible_candidate" and ev.info["cand"] == 0
    s.rollback(mark)
    s.check_invariants()


def test_row_with_unbounded_continuous_variable_is_uninformative():
    # x binary, y continuous free: x + y <= 5 says nothing about x (minact = -inf)
    inst = Instance.from_rows("milp", [({0: 1, 1: 1}, "<=", 5), ({0: 1, 2: 1}, "<=", 1)], c=[1.0, 0.0, 0.0],
                              lb=[0, -np.inf, 0], ub=[1, np.inf, 1], is_int=[True, False, True])
    p, s = Propagator(inst), PartialState(inst)
    ev = p.propagate(s)
    assert ev.status == UNKNOWN and not inst.is_pure_ip
    assert s.lb_work[0] == 0 and s.ub_work[0] == 1 and s.fixed[0] == -1
    assert s.lb_work[1] == -np.inf                         # nothing bounds y from below
    assert 5 <= s.ub_work[1] <= 5 + 1e-5                   # y <= 5 - min(x) is a valid tightening
    # with every token fixed a MILP is UNKNOWN (recourse needed), never PASS
    ev, mark = p.try_block(s, [(0, 1), (1, 0)])
    assert ev.status == UNKNOWN and ev.info["all_tokens_fixed"] and ev.reason == "all_tokens_fixed_needs_recourse"
    # a bounded continuous variable is informative: x + y <= 1 with y in [0.5, 2] forces x = 0
    inst2 = Instance.from_rows("milp2", [({0: 1, 1: 1}, "<=", 1)], c=[1.0, 0.0],
                               lb=[0, 0.5], ub=[1, 2], is_int=[True, False])
    s2 = PartialState(inst2)
    assert Propagator(inst2).propagate(s2).status == UNKNOWN and s2.fixed[0] == 0


def test_pass_only_with_verified_witness_and_prune_on_inadmissible_block():
    inst = _binaries("w", [({0: 1, 1: 1}, "<=", 1), ({1: 1, 2: 1}, ">=", 1)], 3)
    p, s = Propagator(inst), PartialState(inst)
    ev, mark = p.try_block(s, [(0, 1)])                    # -> z2 = 0 -> z3 = 1
    assert ev.status == PASS and ev.witness.tolist() == [1, 0, 1] and ev.n_fixed == 3
    assert ev.info["objective"] == 2.0
    # a block naming an inadmissible candidate is rejected in the scope of that block
    ev2, mark2 = p.try_block(s, [(1, 1)])
    assert ev2.status == PRUNE and ev2.reason == "inadmissible_candidate"
    assert ev2.info["token"] == 1 and ev2.info["cand"] == 1 and ev2.implicated == [0]
    assert mark2 == s.snapshot()                           # nothing was applied
    s.rollback(mark)
    s.check_invariants()


def test_incremental_propagation_matches_full_propagation():
    inst = _three_jobs()
    p = Propagator(inst)
    s = PartialState(inst)
    ev, mark = p.try_block(s, [(0, 1)])
    assert ev.status == PASS
    full = PartialState(inst)
    full.fix(0, 1, True, {"decision": 0})
    assert p.propagate(full).status == PASS
    for k in ("fixed", "decision", "lb_work", "ub_work", "adm", "n_adm"):
        assert np.array_equal(s.state_dict()[k], full.state_dict()[k])
    assert changed_vars(s, mark).tolist() == [0, 1, 2, 3, 4, 5]
    # an incremental call touching an unrelated variable visits only its rows
    s3 = PartialState(inst)
    ev3 = p.propagate(s3, touched_vars=np.array([5]))
    assert ev3.status == UNKNOWN and ev3.info["n_rows_visited"] == 1 and ev3.info["n_passes"] == 1
    assert p.propagate(s3, touched_vars=np.zeros(0, np.int64)).info["n_passes"] == 0


def test_pass_limit_returns_unknown_with_valid_partial_tightening():
    # a chain x0 <= x1 <= x2 <= x3 <= 0 needs several passes from the last row
    rows = [({0: 1, 1: -1}, "<=", 0), ({1: 1, 2: -1}, "<=", 0), ({2: 1, 3: -1}, "<=", 0), ({3: 1}, "<=", 0)]
    inst = _binaries("chain", rows, 4)
    capped = Propagator(inst, max_passes=1)
    s = PartialState(inst)
    ev = capped.propagate(s, touched_vars=np.array([3]))
    assert ev.status == UNKNOWN and ev.reason == "pass_limit" and ev.info["fixpoint"] is False
    assert s.fixed[3] == 0 and s.fixed[2] == -1                   # only the seeded row was processed
    ev = Propagator(inst).propagate(s, touched_vars=np.array([3]))
    assert ev.status == PASS and ev.witness.tolist() == [0, 0, 0, 0] and ev.info["fixpoint"] is True
    s.check_invariants()


def test_remask_drops_dependent_implications_and_keeps_the_rest():
    # two independent conflicts: z0 + z1 <= 1 and z2 + z3 <= 1
    inst = _binaries("rm", [({0: 1, 1: 1}, "<=", 1), ({2: 1, 3: 1}, "<=", 1)], 4)
    p, s = Propagator(inst), PartialState(inst)
    ev, _ = p.try_block(s, [(0, 1)])
    ev, _ = p.try_block(s, [(2, 1)])
    assert s.fixed.tolist() == [1, 0, 1, 0] and s.decision.tolist() == [True, False, True, False]
    new = s.remask([0], propagator=p)
    assert new is not s
    assert new.fixed.tolist() == [-1, -1, 1, 0] and new.decision.tolist() == [False, False, True, False]
    assert new.ub_work.tolist() == [1, 1, 1, 0] and new.lb_work.tolist() == [0, 0, 1, 0]
    assert s.fixed.tolist() == [1, 0, 1, 0]                 # the original state is untouched
    # freeing nothing reproduces the state. Freeing everything gives a fresh state
    same = s.remask(np.zeros(0, dtype=np.int64), propagator=p)
    assert same.fixed.tolist() == s.fixed.tolist() and same.decision.tolist() == s.decision.tolist()
    fresh = s.remask(s.decision_tokens(), propagator=p)
    assert fresh.mask_fraction() == 1.0 and fresh.snapshot() == 0
    # heuristic restrictions (and the implied fixings they caused) are dropped as well
    s2 = PartialState(inst)
    s2.remove(1, 1, {"heuristic": "topk"})                # z1 in {0}: implied fixing, restricted scope
    assert s2.restricted_domains and s2.fixed[1] == 0
    assert p.try_block(s2, [(2, 1)])[0].status == UNKNOWN
    new2 = s2.remask([], propagator=p)
    assert not new2.restricted_domains and new2.fixed.tolist() == [-1, -1, 1, 0]


def test_remask_replay_failure_raises():
    inst = _binaries("rf", [({0: 1, 1: 1}, "==", 1)], 2)
    p, s = Propagator(inst), PartialState(inst)
    s.fix(0, 0, True, {"decision": 0})
    s.fix(1, 0, True, {"decision": 1})      # contradictory pair, never propagated
    with pytest.raises(Contradiction) as ei:
        s.remask([], propagator=p)
    assert ei.value.kind == "replay_failed" and ei.value.info["evidence"].status == PRUNE


def test_conflict_instances_planted_transversal_passes_and_infeasible_control_prunes():
    rng = np.random.default_rng(3)
    inst = gen_conflict(rng, ConflictParams(n_classes=8, k=5, deg_ratio=0.35, plant=True), "cf")
    planted = np.asarray(inst.meta["planted"])
    tk = inst.tokens()
    x_planted = np.zeros(inst.n)
    x_planted[planted] = 1.0
    tok = tk.encode(x_planted)
    p, s = Propagator(inst), PartialState(inst)
    assert p.propagate(s).status == UNKNOWN
    block = [(t, int(tok[t])) for t in range(tk.n_tokens)]
    ev, mark = p.try_block(s, block[:4])
    assert ev.status in (UNKNOWN, PASS)
    ev, mark = p.try_block(s, block[4:])
    assert ev.status == PASS and np.array_equal(ev.witness, x_planted)
    # provably infeasible control: two classes fully cross-connected
    inst_inf = gen_conflict(np.random.default_rng(4), ConflictParams(n_classes=6, k=4, deg_ratio=0.5, infeasible=True), "inf")
    i, _j = inst_inf.meta["infeasible_construction"]["classes"]
    p2, s2 = Propagator(inst_inf), PartialState(inst_inf)
    ev0 = p2.propagate(s2)
    assert ev0.status in (UNKNOWN, PRUNE)
    if ev0.status == UNKNOWN:
        ev, mark = p2.try_block(s2, [(i, 0)])
        assert ev.status == PRUNE and ev.implicated == [i]
        s2.rollback(mark)
        s2.check_invariants()


# ---------------------------------------------------------------------------
# randomized brute-force soundness
# ---------------------------------------------------------------------------
_DOM_POOL = np.array([-2, -1, 0, 1, 2, 3, 5])


def _random_instance(rng: np.random.Generator, name: str) -> tuple[Instance, np.ndarray]:
    """Tiny feasible instance: optional one group, binaries, gapped and interval
    integers, 1-6 signed rows (2-5 variables each) of all senses built around a
    random point (so the instance is feasible and the root state is consistent)."""
    n = int(rng.integers(3, 8))
    lb, ub = np.zeros(n), np.ones(n)
    domains: list = [None] * n
    groups, k = None, 0
    if n >= 4 and rng.random() < 0.6:
        k = int(rng.integers(2, 4))
        groups = [np.arange(k)]
    for i in range(k, n):
        r = rng.random()
        if r < 0.45:
            continue                                        # binary
        if r < 0.8:
            D = np.sort(rng.choice(_DOM_POOL, size=int(rng.integers(2, 4)), replace=False))
            domains[i], lb[i], ub[i] = D, D.min(), D.max()  # gapped domain
        else:
            ub[i] = int(rng.integers(2, 4))                  # interval integer {0..ub}
    x = np.zeros(n)
    if k:
        x[int(rng.integers(0, k))] = 1.0
    for i in range(k, n):
        D = domains[i] if domains[i] is not None else np.arange(int(lb[i]), int(ub[i]) + 1)
        x[i] = float(rng.choice(D))
    rows: list = []
    if k:
        rows.append(({i: 1.0 for i in range(k)}, "==", 1.0))
    for _ in range(int(rng.integers(1, 7))):
        vs = rng.choice(n, size=int(rng.integers(2, min(5, n) + 1)), replace=False)
        coef = {int(v): float(rng.choice([-3, -2, -1, 1, 2, 3])) for v in vs}
        act = sum(a * x[v] for v, a in coef.items())
        sense = str(rng.choice(["<=", "==", ">="]))
        slack = float(rng.integers(0, 3))
        rhs = act + slack if sense == "<=" else act - slack if sense == ">=" else act
        rows.append((coef, sense, rhs))
    inst = Instance.from_rows(name, rows, c=rng.uniform(-1, 1, size=n), lb=lb, ub=ub,
                              is_int=np.ones(n, bool), domains=domains, groups=groups)
    return inst, x


def _enumerate_feasible(inst: Instance) -> tuple[np.ndarray, np.ndarray]:
    """All feasible token assignments ``(P, T)`` and their vectors ``(P, n)``."""
    tk = inst.tokens()
    sizes = tk.sizes()
    grid = np.indices(tuple(int(s) for s in sizes)).reshape(tk.n_tokens, -1).T
    P = grid.shape[0]
    X = np.zeros((P, inst.n))
    for t in range(tk.n_tokens):
        cands = tk.cands(t)
        if tk.kind[t] == VAR_TOKEN:
            X[:, tk.var[t]] = cands[grid[:, t]]
        else:
            X[np.arange(P), cands[grid[:, t]]] = 1.0
    act = X @ inst.A.T.toarray()
    ok = np.ones(P, bool)
    for j in range(inst.m):
        if inst.sense[j] == 0:
            ok &= act[:, j] <= inst.b[j] + 1e-9
        elif inst.sense[j] == 2:
            ok &= act[:, j] >= inst.b[j] - 1e-9
        else:
            ok &= np.abs(act[:, j] - inst.b[j]) <= 1e-9
    return grid[ok], X[ok]


def _assert_sound(s: PartialState, TOK: np.ndarray, XF: np.ndarray) -> None:
    """Every feasible completion respects the working bounds, admissibility and fixings."""
    assert np.all(XF >= s.lb_work - 1e-9) and np.all(XF <= s.ub_work + 1e-9), "bound not implied"
    for t in range(s.n_tokens):
        adm = s.admissible(t)
        assert adm[TOK[:, t]].all(), f"token {t}: inadmissible candidate is feasible"
        if s.fixed[t] >= 0:
            assert np.all(TOK[:, t] == s.fixed[t])


def test_random_bruteforce_soundness_and_rollback():
    rng = np.random.default_rng(20240922)
    n_inst, n_cases, n_infeasible, n_detected, n_pass = 150, 0, 0, 0, 0
    for it in range(n_inst):
        inst, x_star = _random_instance(rng, f"r{it}")
        assert inst.verify(x_star)[0]
        TOK, XF = _enumerate_feasible(inst)
        assert TOK.shape[0] >= 1
        tk = inst.tokens()
        sizes = tk.sizes()
        p = Propagator(inst)
        for _trial in range(3):
            s = PartialState(inst)
            ev0 = p.propagate(s)
            assert ev0.status != PRUNE, "root propagation pruned a feasible instance"
            s.check_invariants()
            _assert_sound(s, TOK, XF)
            keep = np.ones(TOK.shape[0], bool)
            for _step in range(3):
                d0 = s.state_dict()
                free = s.masked_tokens()
                if free.size == 0:
                    break
                nb = int(rng.integers(1, free.size + 1))
                toks = rng.choice(free, size=nb, replace=False)
                block = [(int(t), int(rng.integers(0, sizes[t]))) for t in toks]
                ev, mark = p.try_block(s, block)
                s.check_invariants()
                n_cases += 1
                cons = keep.copy()
                for t, a in block:
                    cons &= TOK[:, t] == a
                if cons.any():
                    assert ev.status != PRUNE, f"unsound PRUNE: {ev.reason} {ev.info}"
                    _assert_sound(s, TOK[cons], XF[cons])
                    if ev.status == PASS:
                        n_pass += 1
                        ok, _ = inst.verify(ev.witness)
                        assert ok and all(tk.encode(ev.witness)[t] == a for t, a in block)
                    # incremental propagation agrees with a full replay of the decisions
                    replay = s.remask(np.zeros(0, np.int64), propagator=p)
                    assert np.array_equal(replay.fixed, s.fixed) and np.array_equal(replay.lb_work, s.lb_work)
                    assert np.array_equal(replay.ub_work, s.ub_work) and np.array_equal(replay.adm, s.adm)
                else:
                    n_infeasible += 1
                    if ev.status == PRUNE:
                        n_detected += 1
                        assert set(ev.implicated) <= set(s.decision_tokens().tolist())
                        if ev.reason != "inadmissible_candidate":
                            assert ev.implicated, "a contradiction below a feasible root must name a decision"
                    else:
                        assert ev.status == UNKNOWN          # undetected: allowed (necessary condition only)
                if ev.status == PRUNE:
                    s.rollback(mark)
                    assert _dicts_equal(d0, s.state_dict()), "rollback is not exact"
                    s.check_invariants()
                else:
                    keep = cons
    rate = n_detected / n_infeasible if n_infeasible else float("nan")
    print(f"\nsoundness: {n_cases} random blocks on {n_inst} instances, {n_infeasible} infeasible, "
          f"detection rate {rate:.3f}, {n_pass} PASS witnesses")
    assert n_infeasible > 20 and n_cases - n_infeasible > 50
