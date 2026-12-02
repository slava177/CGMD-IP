"""Tests for cgmde.solver.lp (ResidualLP) on TINY instances. `odd_cycle` (an LP-feasible, integer-infeasible
system) is the main test."""
import itertools
import math

import numpy as np
import pytest

from cgmde.instance import EQ, GE, LE, Instance
from cgmde.solver.lp import ResidualLP, lagrangian_bound, row_sides
from cgmde.status import PASS, PRUNE, UNKNOWN, Evidence

BACKENDS = ("soplex", "highs")


def tiny_binary():
    # min x0 + 2 x1 + 3 x2  s.t. x0 + x1 >= 1, x1 + x2 <= 1, x0 - x2 <= 0 . LP optimum (0,1,0) obj 2 (integral)
    return Instance.from_rows("tiny", [({0: 1, 1: 1}, ">=", 1), ({1: 1, 2: 1}, "<=", 1),
                                       ({0: 1, 2: -1}, "<=", 0)], c=[1, 2, 3])


def odd_cycle():
    # z1+z2 = z2+z3 = z1+z3 = 1 has LP solution (1/2,1/2,1/2) and no integer solution
    return Instance.from_rows("odd_cycle", [({0: 1, 1: 1}, "==", 1), ({1: 1, 2: 1}, "==", 1),
                                            ({0: 1, 2: 1}, "==", 1)], c=[0, 0, 0])


def gap_domain():
    # x0 in {0, 3}, x1 binary, x0 - 2 x1 == 1 -> LP min x0: x0 = 1 (integral!) but 1 is not in {0, 3}
    return Instance.from_rows("gap", [({0: 1, 1: -2}, "==", 1)], c=[1.0, 0.0], lb=[0, 0], ub=[3, 1],
                              is_int=[True, True], domains=[np.array([0, 3]), None])


def mixed_instance():
    # x0 binary, x1 int [0,3], x2 continuous [0,10]. X0 + x1 - x2 <= 0.5, x1 + x2 >= 2.5. Min x0 + x1 + 0.1 x2
    return Instance.from_rows("milp", [({0: 1, 1: 1, 2: -1}, "<=", 0.5), ({1: 1, 2: 1}, ">=", 2.5)],
                              c=[1, 1, 0.1], lb=[0, 0, 0], ub=[1, 3, 10], is_int=[True, True, False])


def check_evidence_invariants(inst, ev: Evidence, lb, ub, tau):
    assert isinstance(ev, Evidence) and ev.status in (PASS, PRUNE, UNKNOWN)
    assert ev.info["backend"] in BACKENDS and ev.cutoff == tau
    if ev.status == PASS:
        assert ev.witness is not None and ev.reason == "lp_integral_witness"
        ok, info = inst.verify(ev.witness, tau=tau)
        assert ok, info
        assert np.all(ev.witness >= lb - 1e-6) and np.all(ev.witness <= ub + 1e-6)
        assert ev.bound is not None and ev.bound <= info["objective"] + 1e-6 * max(1.0, abs(info["objective"]))
    if ev.status == PRUNE:
        assert ev.reason in ("lp_infeasible", "lp_bound_above_cutoff") and ev.witness is None
        if ev.reason == "lp_bound_above_cutoff":
            assert ev.bound is not None and tau is not None and ev.bound > tau and ev.tolerance_based
        elif ev.tolerance_based:
            assert ev.info.get("certified") is not None
    if ev.status == UNKNOWN and ev.bound is not None and "lp_obj" in ev.info:
        assert ev.bound <= ev.info["lp_obj"] + 1e-6 * max(1.0, abs(ev.info["lp_obj"]))


# ---------------------------------------------------------------------------
@pytest.mark.parametrize("backend", BACKENDS)
def test_lp_feasible_integer_infeasible_is_unknown(backend):
    inst = odd_cycle()
    rlp = ResidualLP(inst, backend=backend)
    assert rlp.backend == backend
    ev = rlp.check(inst.lb, inst.ub)
    check_evidence_invariants(inst, ev, inst.lb, inst.ub, None)
    assert ev.status == UNKNOWN and ev.reason == "lp_fractional"
    assert np.allclose(rlp.x, 0.5) and np.allclose(ev.info["x"], 0.5) and ev.info["n_fractional"] == 3
    assert ev.bound == pytest.approx(0.0, abs=1e-9) and ev.info["backend"] == backend
    # with a cutoff below the LP value it PRUNEs for the cutoff only. At the value it stays UNKNOWN
    ev = rlp.check(inst.lb, inst.ub, tau=-1.0)
    assert ev.status == PRUNE and ev.reason == "lp_bound_above_cutoff" and ev.cutoff == -1.0
    ev = rlp.check(inst.lb, inst.ub, tau=0.0)
    assert ev.status == UNKNOWN
    # fixing z1 = 1 makes the residual LP infeasible (z2 = 0, z3 = 0 but z2 + z3 = 1)
    ev = rlp.check(np.array([1.0, 0.0, 0.0]), inst.ub)
    check_evidence_invariants(inst, ev, np.array([1.0, 0.0, 0.0]), inst.ub, None)
    assert ev.status == PRUNE and ev.reason == "lp_infeasible" and ev.tolerance_based
    if backend == "soplex":
        assert ev.info["certified"] is True and ev.info["farkas_margin"] > 0


@pytest.mark.parametrize("backend", BACKENDS)
def test_infeasible_bounds_prune(backend):
    inst = tiny_binary()
    rlp = ResidualLP(inst, backend=backend)
    lb, ub = inst.lb, np.array([1.0, 0.0, 0.0])                   # x1 = x2 = 0: x0 >= 1 and x0 <= 0
    ev = rlp.check(lb, ub)
    check_evidence_invariants(inst, ev, lb, ub, None)
    assert ev.status == PRUNE and ev.reason == "lp_infeasible" and ev.tolerance_based is True
    assert ev.info["lp_status"] == "infeasible" and ev.n_fixed == 2
    if backend == "soplex":
        assert ev.info["certified"] is True
    else:
        assert ev.info["certified"] is False                     # HiGHS via scipy gives no ray: solver status trusted
    # an empty integer domain is an exact contradiction, no LP is solved
    n0 = rlp.n_solves
    ev = rlp.check(np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 1.0]))
    assert ev.status == PRUNE and ev.reason == "lp_infeasible" and ev.tolerance_based is False
    assert ev.info["cause"] == "empty_domain" and ev.info["variables"] == [0] and rlp.n_solves == n0
    ev = rlp.check(np.array([0.3, 0.0, 0.0]), np.array([0.7, 1.0, 1.0]))      # no integer in [0.3, 0.7]
    assert ev.status == PRUNE and ev.tolerance_based is False and rlp.n_solves == n0
    # after an infeasible solve the LP recovers
    ev = rlp.check(inst.lb, inst.ub)
    assert ev.status == PASS and ev.witness.tolist() == [0.0, 1.0, 0.0]


@pytest.mark.parametrize("backend", BACKENDS)
def test_bound_above_cutoff_prunes_with_bound(backend):
    inst = tiny_binary()
    rlp = ResidualLP(inst, backend=backend)
    ev = rlp.check(inst.lb, inst.ub, tau=1.5)
    check_evidence_invariants(inst, ev, inst.lb, inst.ub, 1.5)
    assert ev.status == PRUNE and ev.reason == "lp_bound_above_cutoff"
    assert ev.bound == pytest.approx(2.0, abs=1e-9) and ev.cutoff == 1.5 and ev.tolerance_based
    assert ev.info["bound_kind"] == "dual" and ev.info["lp_obj"] == pytest.approx(2.0, abs=1e-9)
    assert rlp.bound == pytest.approx(2.0, abs=1e-9)
    # tau exactly at the value: "objective <= tau" is satisfiable -> PASS (same semantics as Instance.verify)
    ev = rlp.check(inst.lb, inst.ub, tau=2.0)
    assert ev.status == PASS and ev.cutoff == 2.0
    ev = rlp.check(inst.lb, inst.ub, tau=2.0 - 5e-7)                       # inside the cutoff tolerance
    assert ev.status == PASS
    ev = rlp.check(inst.lb, inst.ub, tau=2.0 - 2e-6)
    assert ev.status == PRUNE and ev.reason == "lp_bound_above_cutoff"
    ev = rlp.check(inst.lb, inst.ub, tau=math.inf)
    assert ev.status == PASS and ev.cutoff is None


@pytest.mark.parametrize("backend", BACKENDS)
def test_integral_optimum_passes_with_verified_witness(backend):
    inst = tiny_binary()
    rlp = ResidualLP(inst, backend=backend)
    ev = rlp.check(inst.lb, inst.ub)
    check_evidence_invariants(inst, ev, inst.lb, inst.ub, None)
    assert ev.status == PASS and ev.witness.tolist() == [0.0, 1.0, 0.0]
    assert ev.bound == pytest.approx(2.0, abs=1e-9) and ev.info["verify"]["feasible"] is True
    assert ev.n_fixed == 0 and ev.restricted_domains is False
    ev = rlp.check(inst.lb, np.array([1.0, 0.0, 1.0]))                      # x1 = 0 -> (1,0,1) obj 4
    assert ev.status == PASS and ev.witness.tolist() == [1.0, 0.0, 1.0] and ev.bound == pytest.approx(4.0, abs=1e-9)
    assert ev.n_fixed == 1
    # state for guidance features
    assert rlp.x.shape == (3,) and rlp.duals.shape == (3,) and rlp.last_status == "optimal" and rlp.n_solves == 2
    if backend == "soplex":
        assert rlp.redcost is not None and rlp.redcost.shape == (3,)
    # scope fields are recorded as given
    ev = rlp.check(inst.lb, inst.ub, tau=5.0, n_fixed=7, restricted_domains=True)
    assert ev.status == PASS and ev.cutoff == 5.0 and ev.n_fixed == 7 and ev.restricted_domains is True


@pytest.mark.parametrize("backend", BACKENDS)
def test_gapped_domain_integral_lp_value_is_not_a_pass(backend):
    inst = gap_domain()
    rlp = ResidualLP(inst, backend=backend)
    ev = rlp.check(inst.lb, inst.ub)
    check_evidence_invariants(inst, ev, inst.lb, inst.ub, None)
    assert ev.status == UNKNOWN and ev.reason == "lp_out_of_domain"
    assert abs(ev.info["x"][0] - 1.0) <= 1e-9 and ev.bound == pytest.approx(1.0, abs=1e-9)
    # the hull of {0,3} within working bounds [0,2] is {0} -> x0 = 0 -> row 0 - 2 x1 == 1 infeasible
    ev = rlp.check(np.array([0.0, 0.0]), np.array([2.0, 1.0]))
    assert ev.status == PRUNE and ev.reason == "lp_infeasible"
    # x0 fixed to 3 -> x1 = 1 -> integral, in domain, verified
    ev = rlp.check(np.array([3.0, 0.0]), np.array([3.0, 1.0]))
    assert ev.status == PASS and ev.witness.tolist() == [3.0, 1.0]
    # working bounds that exclude every domain value are an exact PRUNE
    ev = rlp.check(np.array([1.0, 0.0]), np.array([2.0, 1.0]))
    assert ev.status == PRUNE and ev.tolerance_based is False and ev.info["cause"] == "empty_domain"
    # one variable with domain {0, 2} and LP value 1 (fixed by bounds) -> exact PRUNE
    one = Instance.from_rows("dom", [({0: 1}, "<=", 2)], c=[1.0], lb=[0], ub=[2], is_int=[True],
                             domains=[np.array([0, 2])])
    ev = ResidualLP(one, backend=backend).check(np.array([1.0]), np.array([1.0]))
    assert ev.status == PRUNE and ev.tolerance_based is False


@pytest.mark.parametrize("backend", BACKENDS)
def test_mixed_instance_continuous_part_from_lp(backend):
    inst = mixed_instance()
    rlp = ResidualLP(inst, backend=backend)
    ev = rlp.check(inst.lb, inst.ub)
    check_evidence_invariants(inst, ev, inst.lb, inst.ub, None)
    assert ev.status == PASS and ev.witness[0] == 0.0 and ev.witness[1] == 0.0
    assert abs(ev.witness[2] - 2.5) <= 1e-6 and ev.bound == pytest.approx(0.25, abs=1e-6)
    # fixing x1 = 1: LP gives x2 = 1.5, obj 1.15, integral -> PASS
    ev = rlp.check(np.array([0.0, 1.0, 0.0]), np.array([1.0, 1.0, 10.0]))
    assert ev.status == PASS and abs(ev.witness[2] - 1.5) <= 1e-6 and ev.bound == pytest.approx(1.15, abs=1e-6)
    # x2 <= 1 -> x1 >= 1.5 (hull allows 1.5) but x1 <= 1.5 -> LP feasible at x1 = 1.5, fractional -> UNKNOWN
    ev = rlp.check(inst.lb, np.array([1.0, 3.0, 1.0]))
    assert ev.status == UNKNOWN and ev.reason == "lp_fractional" and ev.bound is not None


def test_backend_selection_and_fallback_info():
    inst = tiny_binary()
    auto = ResidualLP(inst)
    assert auto.backend == "soplex" and auto.fallback_reason is None
    assert ResidualLP(inst, backend="highs").backend == "highs"
    with pytest.raises(ValueError):
        ResidualLP(inst, backend="glpk")
    for be in BACKENDS:
        assert ResidualLP(inst, backend=be).check(inst.lb, inst.ub).info["backend"] == be
    with pytest.raises(ValueError):
        auto.check(inst.lb, inst.ub, time_limit=0.0)
    with pytest.raises(ValueError):
        auto.check(inst.lb, inst.ub, tau=math.nan)
    with pytest.raises(ValueError):
        auto.check(np.zeros(2), inst.ub)
    with pytest.raises(ValueError):
        auto.check(np.array([np.nan, 0, 0]), inst.ub)


def test_lagrangian_bound_hand_computed():
    inst = tiny_binary()
    lhs, rhs = row_sides(inst)
    assert lhs.tolist() == [1.0, -math.inf, -math.inf] and rhs.tolist() == [math.inf, 1.0, 0.0]
    lb, ub = inst.lb, inst.ub
    # optimal multipliers of the LP (SCIP LPI convention): y = (2, 0, -1) -> d = c - A^T y = (1-2+1, 2-2, 3+... )
    y = np.array([2.0, 0.0, -1.0])
    b, mag = lagrangian_bound(inst.A, lhs, rhs, lb, ub, inst.c, y)
    assert b == pytest.approx(2.0) and mag > 0                        # tight: equals the LP optimum
    # any multipliers give a valid (weaker) bound
    for yy in (np.zeros(3), np.array([1.0, 0.0, 0.0]), np.array([0.5, -0.5, -0.5]), np.array([3.0, -2.0, -2.0])):
        bb, _ = lagrangian_bound(inst.A, lhs, rhs, lb, ub, inst.c, yy)
        assert bb <= 2.0 + 1e-12
    # a negative multiplier on a row with rhs = +inf yields -inf (useless but valid), never NaN
    bb, _ = lagrangian_bound(inst.A, lhs, rhs, lb, ub, inst.c, np.array([-1.0, 0.0, 0.0]))
    assert bb == -math.inf
    # zero multipliers never combine with infinite data
    bb, _ = lagrangian_bound(inst.A, lhs, rhs, lb, np.array([1.0, 1.0, math.inf]), inst.c, np.zeros(3))
    assert bb == pytest.approx(0.0) and not math.isnan(bb)
    # Farkas certificate: with x1 = x2 = 0 the ray y = (1, 0, -1) proves infeasibility (c = 0, bound 1 > 0)
    ub2 = np.array([1.0, 0.0, 0.0])
    f, _ = lagrangian_bound(inst.A, lhs, rhs, lb, ub2, np.zeros(3), np.array([1.0, 0.0, -1.0]))
    assert f == pytest.approx(1.0)
    f, _ = lagrangian_bound(inst.A, lhs, rhs, lb, ub, np.zeros(3), np.array([1.0, 0.0, -1.0]))
    assert f <= 0.0                                                    # no certificate when feasible


def test_hull_bounds_and_warm_reuse():
    inst = mixed_instance()
    rlp = ResidualLP(inst)
    lo, hi, empty = rlp.hull_bounds(np.array([0.2, 0.7, -3.0]), np.array([0.9, 2.2, 4.0]))
    assert lo.tolist() == [1.0, 1.0, 0.0] and hi.tolist() == [0.0, 2.0, 4.0] and empty.tolist() == [True, False, False]
    lo, hi, empty = rlp.hull_bounds(inst.lb, inst.ub)
    assert not empty.any() and lo.tolist() == [0.0, 0.0, 0.0] and hi.tolist() == [1.0, 3.0, 10.0]
    # repeated checks with the same bounds change nothing in the LP (bounds tracked) and stay consistent
    e1 = rlp.check(inst.lb, inst.ub)
    e2 = rlp.check(inst.lb, inst.ub)
    assert e1.status == e2.status == PASS and np.allclose(e1.witness, e2.witness) and rlp.n_solves == 2


# ---------------------------------------------------------------------------
# randomized brute-force soundness (tiny random MILPs, exact enumeration, both backends)
def random_tiny(rng: np.random.Generator, k: int) -> Instance:
    n = int(rng.integers(2, 7))
    m = int(rng.integers(1, 5))
    is_int = np.ones(n, dtype=bool)
    lb = np.zeros(n)
    ub = np.ones(n)
    for i in range(n):
        if rng.random() < 0.25:
            ub[i] = float(rng.integers(2, 4))
    if n >= 3 and rng.random() < 0.3:
        is_int[n - 1] = False
        ub[n - 1] = 2.0
    domains = None
    gen = [i for i in range(n) if is_int[i] and ub[i] >= 2]
    if gen and rng.random() < 0.5:
        domains = [None] * n
        domains[gen[0]] = np.array([0, int(ub[gen[0]])])
    A = rng.integers(-3, 4, size=(m, n)).astype(float)
    x0 = np.array([float(rng.integers(0, int(ub[i]) + 1)) if is_int[i] else float(rng.uniform(0, ub[i]))
                   for i in range(n)])
    if domains is not None:
        x0[gen[0]] = float(rng.choice(domains[gen[0]]))
    senses = [["<=", "==", ">="][int(s)] for s in rng.choice(3, size=m, p=[0.45, 0.2, 0.35])]
    b = A @ x0 + rng.integers(-2, 3, size=m)
    c = rng.integers(-3, 4, size=n).astype(float)
    rows = [({j: float(A[r, j]) for j in range(n) if A[r, j] != 0}, senses[r], float(b[r])) for r in range(m)]
    return Instance.from_rows(f"rand{k}", rows, c, lb, ub, is_int, domains)


def brute_force(inst: Instance, lb, ub, tau=None):
    """Exact enumeration over the integer domains within [lb, ub]. At most one continuous
    variable, handled by interval intersection. Returns (best_obj, best_x) or (None, None)."""
    n, A = inst.n, inst.A.toarray()
    ii, cc = inst.int_idx, inst.cont_idx
    assert cc.size <= 1
    doms = []
    for i in ii:
        d = inst.domain(i)
        d = d[(d >= lb[i] - 1e-9) & (d <= ub[i] + 1e-9)]
        if d.size == 0:
            return None, None
        doms.append(d)
    best_obj, best_x = math.inf, None
    for vals in itertools.product(*doms):
        x = np.zeros(n)
        x[ii] = vals
        act = A @ x
        if cc.size:
            j = int(cc[0])
            zlo, zhi = float(lb[j]), float(ub[j])
            ok = True
            for r in range(inst.m):
                a, rest, s, bj = A[r, j], act[r], inst.sense[r], inst.b[r]
                if a == 0:
                    if ((s == LE and rest > bj + 1e-9) or (s == GE and rest < bj - 1e-9)
                            or (s == EQ and abs(rest - bj) > 1e-9)):
                        ok = False
                        break
                    continue
                v = (bj - rest) / a
                if s in (LE, EQ):
                    if a > 0:
                        zhi = min(zhi, v)
                    else:
                        zlo = max(zlo, v)
                if s in (GE, EQ):
                    if a > 0:
                        zlo = max(zlo, v)
                    else:
                        zhi = min(zhi, v)
            if not ok or zlo > zhi + 1e-9:
                continue
            x[j] = zlo if inst.c[j] >= 0 else zhi
        elif inst.violation(x).max() > 1e-9:
            continue
        obj = float(inst.c @ x)
        if tau is not None and obj > tau + 1e-6 * max(1.0, abs(tau)):
            continue
        if obj < best_obj - 1e-12:
            best_obj, best_x = obj, x.copy()
    return (best_obj, best_x) if best_x is not None else (None, None)


def random_task(rng: np.random.Generator, inst: Instance):
    lb, ub = inst.lb.copy(), inst.ub.copy()
    for i in inst.int_idx:
        u = rng.random()
        if u < 0.3:
            lb[i] = ub[i] = float(rng.choice(inst.domain(i)))
        elif u < 0.4 and ub[i] > lb[i]:
            ub[i] = float(rng.integers(int(lb[i]), int(ub[i]) + 1))
    opt, _ = brute_force(inst, lb, ub)
    u = rng.random()
    if opt is None or u < 0.4:
        tau = None
    elif u < 0.6:
        tau = opt
    elif u < 0.8:
        tau = opt - 0.5
    else:
        tau = opt + 1.0
    return lb, ub, tau


def test_brute_force_soundness_random_tiny_instances():
    rng = np.random.default_rng(20240922)
    counts = {"PASS": 0, "PRUNE": 0, "UNKNOWN": 0, "feasible_tasks": 0, "tight": 0}
    for k in range(100):
        inst = random_tiny(rng, k)
        assert inst.n <= 6
        lps = {be: ResidualLP(inst, backend=be) for be in BACKENDS}
        for trial in range(3):
            if trial == 0:
                lb, ub, tau = inst.lb.copy(), inst.ub.copy(), None
            else:
                lb, ub, tau = random_task(rng, inst)
            bf_obj, bf_x = brute_force(inst, lb, ub, tau)
            bf_free, _ = brute_force(inst, lb, ub, None)
            if bf_x is not None:
                counts["feasible_tasks"] += 1
            evs = {}
            for be, rlp in lps.items():
                ev = rlp.check(lb, ub, tau=tau, time_limit=1.0)
                evs[be] = ev
                check_evidence_invariants(inst, ev, lb, ub, tau)
                counts[ev.status] += 1
                ctx = (inst.name, be, lb.tolist(), ub.tolist(), tau, ev.reason, bf_obj)
                if bf_x is not None:
                    assert ev.status != PRUNE, ctx                          # soundness: never prune a feasible task
                    if ev.bound is not None:
                        assert ev.bound <= bf_obj + 1e-6 * max(1.0, abs(bf_obj)), ctx
                if ev.status == PRUNE and ev.reason == "lp_infeasible":
                    assert bf_free is None, ctx
                if ev.status == PRUNE and ev.reason == "lp_bound_above_cutoff":
                    assert bf_free is None or bf_free > tau + 1e-6 * max(1.0, abs(tau)), ctx
                if ev.status == PASS:
                    assert bf_x is not None and inst.objective(ev.witness) >= bf_obj - 1e-6, ctx
                if be == "soplex" and ev.info.get("bound_kind") == "dual":
                    assert abs(ev.bound - ev.info["lp_obj"]) <= 1e-6 * max(1.0, abs(ev.info["lp_obj"])), ctx
                    counts["tight"] += 1
            # the two backends agree on the LP value whenever both solved to optimality
            a, b = evs["soplex"], evs["highs"]
            if "lp_obj" in a.info and "lp_obj" in b.info:
                assert abs(a.info["lp_obj"] - b.info["lp_obj"]) <= 1e-6 * max(1.0, abs(a.info["lp_obj"]))
            if a.reason == "lp_infeasible" and a.info.get("certified"):
                assert b.status == PRUNE and b.reason == "lp_infeasible"
    assert counts["PASS"] > 0 and counts["PRUNE"] > 0 and counts["UNKNOWN"] > 0 and counts["tight"] > 0
    assert counts["feasible_tasks"] >= 100
