"""Tests for cgmde.solver.scip on TINY instances (n <= 30, time limits <= 2 s, no wall-clock assertions)."""
import itertools
import math

import numpy as np
import pytest

from cgmde.instance import EQ, GE, LE, Instance
from cgmde.generators import ecole_gen as ecole
from cgmde.solver.scip import (CUTOFF_TOL, SCIPSettings, SCIPSolver, SolveResult, _from_scip_bound,
                              solve_once)

TL = 2.0   # per-solve time limit (seconds). Tiny instances solve in milliseconds


def tiny_binary():
    # min x0 + 2 x1 + 3 x2  s.t. x0 + x1 >= 1, x1 + x2 <= 1, x0 - x2 <= 0
    # feasible points: (0,1,0) obj 2 (optimum) and (1,0,1) obj 4
    return Instance.from_rows("tiny", [({0: 1, 1: 1}, ">=", 1), ({1: 1, 2: 1}, "<=", 1),
                                       ({0: 1, 2: -1}, "<=", 0)], c=[1, 2, 3])


def mixed_instance():
    # x0 binary, x1 integer in [0,3], x2 continuous in [0,10]
    # x0 + x1 - x2 <= 0.5 . X1 + x2 >= 2.5 . Min x0 + x1 + 0.1 x2  -> x = (0, 0, 2.5), obj 0.25
    return Instance.from_rows("milp", [({0: 1, 1: 1, 2: -1}, "<=", 0.5), ({1: 1, 2: 1}, ">=", 2.5)],
                              c=[1, 1, 0.1], lb=[0, 0, 0], ub=[1, 3, 10], is_int=[True, True, False])


def gapped_instance():
    # x0 in {0, 2}, x1 binary. X0 - x1 <= 1. Min -x0 + 0.5 x1 -> (2, 1) obj -1.5 ((1, 0) would be -1 but 1 is not in the domain)
    return Instance.from_rows("gap", [({0: 1, 1: -1}, "<=", 1)], c=[-1, 0.5], lb=[0, 0], ub=[2, 1],
                              is_int=[True, True], domains=[np.array([0, 2]), None])


def tiny_setcover(seed=3):
    return ecole.sample("setcover", seed, n_rows=12, n_cols=20, density=0.2, max_coef=5)


@pytest.fixture
def solver():
    s = SCIPSolver(tiny_binary())
    yield s
    s.close()


def check_result_invariants(inst, res: SolveResult, cutoff=None, override=None):
    assert res.status in ("optimal", "feasible", "infeasible", "unresolved", "error")
    assert res.wall >= 0 and res.n_nodes >= 0 and isinstance(res.scip_status, str)
    if res.status in ("optimal", "feasible"):
        assert res.x is not None and res.x.shape == (inst.n,) and res.obj is not None
        ok, info = inst.verify(res.x, tau=cutoff if override is None else None)
        assert ok, info
        assert abs(info["objective"] - res.obj) <= 1e-9                    # obj in the ORIGINAL objective
        assert np.array_equal(res.x[inst.int_idx], np.round(res.x[inst.int_idx]))
        if override is None:
            assert res.dual_bound <= res.obj + 1e-6 * max(1.0, abs(res.obj))
            assert res.trace and abs(res.trace[-1][1] - res.info["obj_solve"]) <= 1e-6
            assert abs(res.info["obj_solve"] - res.obj) <= 1e-6
    else:
        assert res.x is None and res.obj is None
    if override is not None:
        assert res.dual_bound == -math.inf and "dual_bound_override" in res.info
    for x, o in res.pool:
        ok, info = inst.verify(x)
        assert ok and abs(info["objective"] - o) <= 1e-9
    assert [o for _, o in res.pool] == sorted(o for _, o in res.pool)
    keys = {x[inst.int_idx].astype(np.int64).tobytes() for x, _ in res.pool}
    assert len(keys) == len(res.pool)                                        # deduplicated
    ts = [t for t, _ in res.trace]
    assert all(0 <= t <= res.wall + 1e-6 for t in ts) and ts == sorted(ts)


# ---------------------------------------------------------------------------
def test_optimal_solve_known_optimum(solver):
    inst = solver.inst
    res = solver.solve(TL)
    check_result_invariants(inst, res)
    assert res.status == "optimal" and res.scip_status == "optimal"
    assert res.obj == 2.0 and res.x.tolist() == [0.0, 1.0, 0.0]
    assert abs(res.dual_bound - 2.0) <= 1e-6
    assert res.pool == [] and res.warm_accepted is None
    assert len(res.trace) >= 1 and abs(res.trace[-1][1] - 2.0) <= 1e-9
    assert res.info["objective_space"] == "original" and res.info["n_sols"] >= 1
    assert solver.n_solves == 1


def test_fixings_change_optimum_and_bounds_are_restored(solver):
    inst = solver.inst
    res = solver.solve(TL, ub=np.array([1.0, 0.0, 1.0]))               # x1 = 0 -> (1,0,1) obj 4
    check_result_invariants(inst, res)
    assert res.status == "optimal" and res.obj == 4.0 and res.x.tolist() == [1.0, 0.0, 1.0]
    assert abs(res.dual_bound - 4.0) <= 1e-6
    res = solver.solve(TL, lb=np.array([1.0, 0.0, 0.0]))               # x0 = 1 -> also (1,0,1)
    assert res.status == "optimal" and res.obj == 4.0
    res = solver.solve(TL)                                            # lb/ub None: original bounds again
    check_result_invariants(inst, res)
    assert res.status == "optimal" and res.obj == 2.0 and res.x.tolist() == [0.0, 1.0, 0.0]
    # bounds looser than the originals are intersected, never relax the instance
    res = solver.solve(TL, lb=np.full(3, -5.0), ub=np.full(3, 5.0))
    assert res.status == "optimal" and res.obj == 2.0
    with pytest.raises(ValueError):
        solver.solve(TL, lb=np.array([1.0, 0.0, 0.0]), ub=np.array([0.0, 1.0, 1.0]))   # empty box
    with pytest.raises(ValueError):
        solver.solve(TL, lb=np.zeros(2))


def test_infeasible_fixings_proven(solver):
    inst = solver.inst
    res = solver.solve(TL, ub=np.array([1.0, 0.0, 0.0]))               # x1 = x2 = 0: x0 >= 1 and x0 <= 0
    check_result_invariants(inst, res)
    assert res.status == "infeasible" and res.scip_status == "infeasible"
    assert res.x is None and res.obj is None and res.dual_bound == math.inf
    assert res.trace == [] and res.pool == []
    # the solver is still usable afterwards and independent of the previous call
    res = solver.solve(TL)
    assert res.status == "optimal" and res.obj == 2.0


def test_cutoff_semantics(solver):
    inst = solver.inst
    res = solver.solve(TL, cutoff=1.5)                                 # optimum is 2 > 1.5: nothing acceptable
    check_result_invariants(inst, res, cutoff=1.5)
    assert res.status not in ("optimal", "feasible") and res.x is None
    assert res.trace == [] and res.pool == []
    assert res.status == "infeasible"                                  # SCIP proves it for the cutoff task
    assert res.info["objlimit"] == 1.5                                 # integral objective: floor(1.5 + tol) + 0.5
    # SCIP may store the (above-cutoff) optimum anyway. It must not turn the answer into 'error'
    # (the cutoff sits just below this draw's optimum)
    sc = tiny_setcover(3)
    opt = solve_once(sc, TL).obj
    res = solve_once(sc, TL, cutoff=opt - 0.5, collect_pool=True)
    assert res.status == "infeasible" and res.x is None and res.pool == [] and res.trace == []
    if res.info["n_sols"]:
        assert res.info["stored_above_cutoff"] >= opt and res.info["n_pool_above_cutoff"] >= 1
    # non-integral objective (continuous variable with cost): plain tolerance-inflated limit
    res = solve_once(mixed_instance(), TL, cutoff=0.25)
    assert res.status == "optimal" and res.info["objlimit"] == pytest.approx(0.25 + CUTOFF_TOL)
    # cutoff == optimum means "objective <= tau": accepted (Instance.verify semantics)
    res = solver.solve(TL, cutoff=2.0)
    check_result_invariants(inst, res, cutoff=2.0)
    assert res.status == "optimal" and res.obj == 2.0
    # cutoff between the two feasible objectives keeps only the optimum
    res = solver.solve(TL, cutoff=3.0, collect_pool=True)
    check_result_invariants(inst, res, cutoff=3.0)
    assert res.status == "optimal" and [o for _, o in res.pool] == [2.0]
    # the cutoff is reset when not given
    res = solver.solve(TL, collect_pool=True)
    assert res.status == "optimal" and res.info["objlimit"] is None
    assert len(res.pool) >= 1 and res.pool[0][1] == 2.0                # the pool SIZE is SCIP-internal (heuristic state)


def test_cutoff_at_optimum_is_found_for_integral_objectives():
    # SCIP rounds the cutoff bound of integral objectives (ceil(limit - feastol) - 1 + delta). A limit only
    # feastol above tau (|tau| <= 1, or integer costs with gcd > 1 that SCIP scales down) would prune every
    # solution with objective == tau and yield a false 'infeasible'.
    # (a) optimum 0 = tau with binaries and costs in {-3..3}:  min -x0 + x1  s.t. x0 <= x1  -> x = (0,0) or (1,1), obj 0
    inst = Instance.from_rows("zero_opt", [({0: 1, 1: -1}, "<=", 0)], c=[-1, 1])
    for tau in (0.0, 0.5, 1e-7, -1e-7):
        res = solve_once(inst, TL, cutoff=tau)
        assert res.status == "optimal" and res.obj == 0.0, (tau, res.status, res.info)
    res = solve_once(inst, TL, cutoff=-0.5)
    assert res.status == "infeasible"
    # (b) integer costs with gcd 2: min 2 x0 + 4 x1  s.t. x0 + x1 >= 1 -> optimum 2
    inst = Instance.from_rows("gcd2", [({0: 1, 1: 1}, ">=", 1)], c=[2, 4])
    for tau in (2.0, 2.4, 3.9):
        res = solve_once(inst, TL, cutoff=tau)
        assert res.status == "optimal" and res.obj == 2.0, (tau, res.status)
        assert res.info["objlimit"] == 2.5 if tau < 3 else res.info["objlimit"] == 3.5
    assert solve_once(inst, TL, cutoff=1.999).status == "infeasible"
    # (c) negative optimum with |tau| <= 1: min -x0 s.t. x0 + x1 <= 1 -> -1
    inst = Instance.from_rows("neg1", [({0: 1, 1: 1}, "<=", 1)], c=[-1, 0])
    assert solve_once(inst, TL, cutoff=-1.0).status == "optimal"
    assert solve_once(inst, TL, cutoff=-1.0 - 1e-7).status == "optimal"          # inside verify's tolerance
    assert solve_once(inst, TL, cutoff=-1.5).status == "infeasible"


def test_warm_start_accepted_and_rejected(solver):
    inst = solver.inst
    res = solver.solve(TL, warm=np.array([1.0, 0.0, 1.0]))              # feasible, obj 4
    check_result_invariants(inst, res)
    assert res.warm_accepted is True and res.status == "optimal" and res.obj == 2.0
    assert res.info["warm"] == "full" and "warm_reason" not in res.info
    assert res.trace[0][1] == 4.0 and res.trace[-1][1] == 2.0            # warm start is the first incumbent
    res = solver.solve(TL, warm=np.array([1.0, 0.0, 0.0]))              # violates x0 - x2 <= 0
    check_result_invariants(inst, res)
    assert res.warm_accepted is False and res.info["warm_reason"] == "scip_check_failed"
    assert res.status == "optimal" and res.obj == 2.0
    # a feasible point outside the working bounds is rejected
    res = solver.solve(TL, ub=np.array([0.0, 1.0, 1.0]), warm=np.array([1.0, 0.0, 1.0]))
    assert res.warm_accepted is False and res.status == "optimal" and res.obj == 2.0
    # a feasible point above the cutoff is rejected without touching SCIP
    res = solver.solve(TL, cutoff=3.0, warm=np.array([1.0, 0.0, 1.0]))
    assert res.warm_accepted is False and res.info["warm_reason"] == "above_cutoff" and res.obj == 2.0
    # warm start that IS the optimum: trace has exactly the warm entry and the final objective equals it
    res = solver.solve(TL, warm=np.array([0.0, 1.0, 0.0]))
    assert res.warm_accepted is True and res.obj == 2.0 and res.trace[0][1] == 2.0 and res.trace[-1][1] == 2.0
    # partial warm start (NaN = unknown) is stored for SCIP's completion heuristic
    res = solver.solve(TL, warm=np.array([np.nan, 1.0, np.nan]))
    check_result_invariants(inst, res)
    assert res.info["warm"] == "partial" and isinstance(res.warm_accepted, bool) and res.obj == 2.0
    with pytest.raises(ValueError):
        solver.solve(TL, warm=np.zeros(2))


def test_pool_collection_distinct_verified_members():
    for inst in (tiny_setcover(3), Instance.from_rows("cover_ties", [({0: 1, 1: 1, 2: 1}, ">=", 1),
                                                                    ({2: 1, 3: 1, 4: 1}, ">=", 1),
                                                                    ({4: 1, 5: 1, 0: 1}, ">=", 1)], c=[1] * 6)):
        res = solve_once(inst, TL, collect_pool=True)
        check_result_invariants(inst, res)
        assert res.status == "optimal" and len(res.pool) >= 2, res.info
        assert res.pool[0][1] == res.obj and np.array_equal(res.pool[0][0], res.x)
        assert res.info["n_pool_failed_verify"] == 0
        assert len({x.tobytes() for x, _ in res.pool}) == len(res.pool)
        for x, _ in res.pool:
            assert set(np.unique(x).tolist()) <= {0.0, 1.0}
    # not requested -> empty, even though SCIP found several solutions
    res = solve_once(tiny_setcover(3), TL)
    assert res.pool == [] and res.status == "optimal"


def test_obj_override_reports_original_objective_and_restores(solver):
    inst = solver.inst
    c2 = np.array([0.0, 5.0, 0.0])                                      # prefers (1,0,1) (override obj 0) over (0,1,0) (5)
    res = solver.solve(TL, obj_override=c2, collect_pool=True)
    check_result_invariants(inst, res, override=c2)
    assert res.status == "optimal" and res.x.tolist() == [1.0, 0.0, 1.0]
    assert res.obj == 4.0                                                # ORIGINAL objective of the incumbent
    assert res.info["objective_space"] == "override" and res.info["obj_solve"] == 0.0
    assert res.dual_bound == -math.inf and abs(res.info["dual_bound_override"] - 0.0) <= 1e-6
    assert res.trace[-1][1] == 0.0                                        # trace is in SCIP's (override) objective
    assert [o for _, o in res.pool] == sorted(o for _, o in res.pool)     # pool objectives are original ones
    assert all(abs(inst.objective(x) - o) <= 1e-9 for x, o in res.pool)
    # the original objective is restored for the next call
    res = solver.solve(TL)
    check_result_invariants(inst, res)
    assert res.status == "optimal" and res.obj == 2.0 and res.x.tolist() == [0.0, 1.0, 0.0]
    assert abs(res.dual_bound - 2.0) <= 1e-6 and res.info["objective_space"] == "original"
    # override combined with a cutoff on the override objective
    res = solver.solve(TL, obj_override=c2, cutoff=1.0)
    assert res.status == "optimal" and res.x.tolist() == [1.0, 0.0, 1.0] and res.obj == 4.0
    with pytest.raises(ValueError):
        solver.solve(TL, obj_override=np.array([1.0, np.inf, 0.0]))


def test_consecutive_solves_are_consistent(solver):
    inst = solver.inst
    base = [solver.solve(TL, collect_pool=True) for _ in range(3)]
    for r in base:
        check_result_invariants(inst, r)
        assert (r.status, r.obj, r.x.tolist()) == ("optimal", 2.0, [0.0, 1.0, 0.0])
        assert [o for _, o in r.pool] == [o for _, o in base[0].pool]
    # interleaving fixings, cutoffs, warm starts and overrides never changes the plain answer
    solver.solve(TL, ub=np.array([1.0, 0.0, 1.0]))
    solver.solve(TL, cutoff=1.0)
    solver.solve(TL, warm=np.array([1.0, 0.0, 1.0]))
    solver.solve(TL, obj_override=np.array([0.0, 5.0, 0.0]))
    r = solver.solve(TL, collect_pool=True)
    check_result_invariants(inst, r)
    assert (r.status, r.obj, r.x.tolist()) == ("optimal", 2.0, [0.0, 1.0, 0.0])
    assert r.pool[0][1] == 2.0 and r.info["objlimit"] is None and r.info["objective_space"] == "original"
    assert solver.n_solves == 8


def test_mixed_integer_continuous_round_trip():
    inst = mixed_instance()
    with SCIPSolver(inst) as s:
        res = s.solve(TL, collect_pool=True)
        check_result_invariants(inst, res)
        assert res.status == "optimal"
        assert res.x[0] == 0.0 and res.x[1] == 0.0 and abs(res.x[2] - 2.5) <= 1e-6
        assert abs(res.obj - 0.25) <= 1e-6 and abs(res.dual_bound - 0.25) <= 1e-6
        # fixing the integer part changes the recourse: x1 = 1 -> x2 >= 1.5 -> x2 = 1.5, obj 1.15
        res = s.solve(TL, lb=np.array([0.0, 1.0, 0.0]), ub=np.array([1.0, 1.0, 10.0]))
        check_result_invariants(inst, res)
        assert res.status == "optimal" and abs(res.x[2] - 1.5) <= 1e-6 and abs(res.obj - 1.15) <= 1e-6
        # warm start with a continuous value
        res = s.solve(TL, warm=np.array([1.0, 0.0, 3.0]))
        assert res.warm_accepted is True and abs(res.obj - 0.25) <= 1e-6
        # infeasible: x2 <= 1 makes x1 >= 1.5 -> x1 >= 2 but x0 + x1 - x2 <= 0.5 needs x1 <= 1.5
        res = s.solve(TL, ub=np.array([1.0, 3.0, 1.0]))
        assert res.status == "infeasible"


def test_gapped_domain_is_respected():
    inst = gapped_instance()
    res = solve_once(inst, TL, collect_pool=True)
    check_result_invariants(inst, res)
    assert res.status == "optimal" and res.x.tolist() == [2.0, 1.0] and res.obj == -1.5
    assert all(x[0] in (0.0, 2.0) for x, _ in res.pool)
    res = solve_once(inst, TL, ub=np.array([1.0, 1.0]))                # only x0 = 0 admissible
    assert res.status == "optimal" and res.x.tolist() == [0.0, 0.0] and res.obj == 0.0
    res = solve_once(inst, TL, warm=np.array([1.0, 0.0]))              # out-of-domain warm start
    assert res.warm_accepted is False and res.obj == -1.5
    res = solve_once(inst, TL, warm=np.array([2.0, 1.0]))
    assert res.warm_accepted is True and res.obj == -1.5


def test_trace_records_incumbents():
    inst = tiny_setcover(3)
    res = solve_once(inst, TL, collect_pool=True)
    assert res.status == "optimal" and len(res.trace) >= 1
    objs = [o for _, o in res.trace]
    assert objs == sorted(objs, reverse=True) and abs(objs[-1] - res.obj) <= 1e-6   # improving incumbents
    assert len(res.trace) >= 2 or len(res.pool) == 1


def test_settings_variants_and_validation():
    inst = mixed_instance()
    for st in (SCIPSettings(emphasis="aggressive", presolve=False, heuristics_freq=-1, node_limit=1000),
               SCIPSettings(emphasis="feasibility", seed=3), SCIPSettings(emphasis="off"),
               SCIPSettings(emphasis="fast", threads=2), SCIPSettings(node_limit=-1, pool_size=5)):
        res = solve_once(inst, TL, settings=st, collect_pool=True)
        check_result_invariants(inst, res)
        assert res.status in ("optimal", "feasible") and abs(res.obj - 0.25) <= 1e-6, (st, res.status)
        if res.status == "optimal":
            assert abs(res.dual_bound - 0.25) <= 1e-6
    for bad in (dict(emphasis="bogus"), dict(threads=0), dict(seed=-1), dict(node_limit=-2), dict(pool_size=0)):
        with pytest.raises(ValueError):
            SCIPSettings(**bad)
    # a node limit of 0 with heuristics off leaves the tiny problem unresolved OR solved in presolve:
    # never 'infeasible' and never 'error'
    res = solve_once(tiny_setcover(3), TL, settings=SCIPSettings(node_limit=0, emphasis="off", presolve=False))
    assert res.status in ("unresolved", "feasible", "optimal")
    with pytest.raises(ValueError):
        solve_once(inst, -1.0)
    with pytest.raises(ValueError):
        solve_once(inst, math.nan)


def test_error_status_when_incumbent_fails_verification():
    inst = tiny_binary()
    inst.verify = lambda x, tau=None, **kw: (False, {"reason": "forced", "objective": 0.0})   # instance attribute shadows the method
    res = solve_once(inst, TL, collect_pool=True)
    assert res.status == "error" and res.x is None and res.obj is None and res.pool == []
    assert res.info["verify"]["reason"] == "forced" and res.info["n_sols"] >= 1


def test_close_and_solve_once():
    inst = tiny_binary()
    s = SCIPSolver(inst)
    s.close()
    s.close()                                                          # idempotent
    with pytest.raises(RuntimeError):
        s.solve(TL)
    res = solve_once(inst, TL, ub=np.array([1.0, 0.0, 1.0]))
    assert res.status == "optimal" and res.obj == 4.0
    assert _from_scip_bound(1e20) == math.inf and _from_scip_bound(-1e20) == -math.inf
    assert _from_scip_bound(3.5) == 3.5 and _from_scip_bound(math.nan) == -math.inf
    with pytest.raises(ValueError):
        SolveResult("bogus", None, None, -math.inf, 0.0, 0, "x")


def test_time_limit_zero_is_unresolved_or_feasible_never_infeasible():
    res = solve_once(tiny_setcover(3), 0.0)
    assert res.status in ("unresolved", "feasible", "optimal") and res.scip_status in ("timelimit", "optimal")
    if res.status == "unresolved":
        assert res.x is None and res.dual_bound <= math.inf


# ---------------------------------------------------------------------------
# randomized brute-force soundness: tiny random MILPs, exact enumeration vs SCIP
def random_tiny(rng: np.random.Generator, k: int) -> Instance:
    n = int(rng.integers(2, 7))
    m = int(rng.integers(1, 5))
    is_int = np.ones(n, dtype=bool)
    lb = np.zeros(n)
    ub = np.ones(n)
    for i in range(n):
        if rng.random() < 0.25:
            ub[i] = float(rng.integers(2, 4))                            # general integer in [0, 2..3]
    if n >= 3 and rng.random() < 0.3:
        is_int[n - 1] = False
        ub[n - 1] = 2.0                                                  # one continuous recourse variable
    domains = None
    gen = [i for i in range(n) if is_int[i] and ub[i] >= 2]
    if gen and rng.random() < 0.5:
        domains = [None] * n
        domains[gen[0]] = np.array([0, int(ub[gen[0]])])                 # gapped domain {0, ub}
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
    """Exact enumeration of the integer assignments within [lb, ub]. At most one continuous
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
    """Random working bounds (fixings / tightenings) and a random cutoff relative to the true optimum."""
    lb, ub = inst.lb.copy(), inst.ub.copy()
    for i in inst.int_idx:
        u = rng.random()
        if u < 0.3:
            v = float(rng.choice(inst.domain(i)))
            lb[i] = ub[i] = v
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
    n_inst, n_feas, n_infeas_proved, n_pool = 100, 0, 0, 0
    for k in range(n_inst):
        inst = random_tiny(rng, k)
        assert inst.n <= 6
        solver = SCIPSolver(inst)
        try:
            for trial in range(2):
                if trial == 0:
                    lb, ub, tau = inst.lb.copy(), inst.ub.copy(), None
                else:
                    lb, ub, tau = random_task(rng, inst)
                bf_obj, bf_x = brute_force(inst, lb, ub, tau)
                res = solver.solve(TL, lb=lb, ub=ub, cutoff=tau, collect_pool=True)
                check_result_invariants(inst, res, cutoff=tau)
                if res.status == "infeasible":
                    assert bf_x is None, (inst.name, lb, ub, tau, bf_obj, bf_x)
                    n_infeas_proved += 1
                if bf_x is None:
                    assert res.status not in ("optimal", "feasible"), (inst.name, res.status, res.obj)
                else:
                    n_feas += 1
                    if res.status == "unresolved":
                        assert res.scip_status == "timelimit"            # only a timeout (a loaded machine) may leave it open
                        continue
                    assert res.status in ("optimal", "feasible"), (inst.name, res.status, res.info)
                    tol = 1e-5 * max(1.0, abs(bf_obj))
                    assert res.obj >= bf_obj - tol
                    if res.status == "optimal":
                        assert abs(res.obj - bf_obj) <= tol, (inst.name, res.obj, bf_obj)
                    assert res.dual_bound <= bf_obj + tol
                    assert np.all(res.x >= lb - 1e-6) and np.all(res.x <= ub + 1e-6)
                    n_pool += len(res.pool)
                    for x, o in res.pool:
                        assert o >= bf_obj - tol and np.all(x >= lb - 1e-6) and np.all(x <= ub + 1e-6)
        finally:
            solver.close()
    assert n_feas >= 60 and n_infeas_proved >= 10 and n_pool >= n_feas     # the generator exercises both sides
