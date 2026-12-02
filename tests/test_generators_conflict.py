"""The conflict-constrained assignment generator of the tests (tests/conflict_gen.py)."""
import itertools

import numpy as np
import pytest

from cgmde.instance import EQ, LE, GROUP_TOKEN
from conflict_gen import (COST_MODES, INFEASIBLE_FRAC, REGIME_SPECS, SIZE_SPECS,
                             ConflictParams, gen_conflict, sample_conflict)


def tiny(regime="poor", seed=0, k=3, n_classes=4, infeasible=False, cost_mode="neutral"):
    spec = REGIME_SPECS[regime]
    p = ConflictParams(n_classes=n_classes, k=k, deg_ratio=float(np.mean(spec["deg_ratio"])),
                       cost_mode=cost_mode, plant=spec["plant"], infeasible=infeasible)
    return gen_conflict(np.random.default_rng(seed), p, name=f"tiny_{regime}")


def check_structure(inst):
    n_cls = inst.meta["n_classes"]
    # groups partition the variables
    allv = np.concatenate(inst.groups)
    assert np.array_equal(np.sort(allv), np.arange(inst.n))
    assert len(inst.groups) == n_cls and [g.size for g in inst.groups] == inst.meta["class_sizes"]
    # exactly one EQ row per group, all-ones on the group, nothing else
    A = inst.A.tocsr()
    eq_rows = np.nonzero(inst.sense == EQ)[0]
    assert eq_rows.size == n_cls
    for g in inst.groups:
        hits = [r for r in eq_rows if np.array_equal(np.sort(A.indices[A.indptr[r]:A.indptr[r + 1]]), g)]
        assert len(hits) == 1
        r = hits[0]
        assert np.all(A.data[A.indptr[r]:A.indptr[r + 1]] == 1.0) and inst.b[r] == 1.0
    # edge rows: two ones, rhs 1, LE, different classes, no duplicates
    gof = inst.group_of()
    le_rows = np.nonzero(inst.sense == LE)[0]
    seen = set()
    for r in le_rows:
        cols = A.indices[A.indptr[r]:A.indptr[r + 1]]
        assert cols.size == 2 and np.all(A.data[A.indptr[r]:A.indptr[r + 1]] == 1.0) and inst.b[r] == 1.0
        assert gof[cols[0]] != gof[cols[1]]
        key = (int(cols.min()), int(cols.max()))
        assert key not in seen
        seen.add(key)
    assert le_rows.size == inst.meta["n_edges"]
    assert np.all(inst.c > 0) and inst.is_pure_ip and np.all(inst.lb == 0) and np.all(inst.ub == 1)
    tk = inst.tokens()
    assert tk.n_tokens == n_cls and np.all(tk.kind == GROUP_TOKEN)
    for key in ("regime", "size", "n_classes", "class_sizes", "max_deg", "uniform_load",
                "feasible_known", "planted", "infeasible_construction", "cost_mode", "seed"):
        assert key in inst.meta, key
    assert inst.meta["uniform_load"] == pytest.approx(inst.meta["max_deg"] / inst.meta["k"])


def test_planted_transversal_is_feasible_via_tokens():
    inst = tiny("poor", seed=3, k=4, n_classes=6)
    assert inst.meta["feasible_known"] and inst.meta["planted"] is not None
    planted = np.asarray(inst.meta["planted"])
    tk = inst.tokens()
    # planted[i] is a variable of class i -> candidate index within the group
    tok = np.array([int(np.nonzero(tk.cands(t) == planted[t])[0][0]) for t in range(tk.n_tokens)])
    x = tk.decode(tok, np.zeros(inst.n))
    ok, info = inst.verify(x)
    assert ok and info["objective"] == pytest.approx(inst.meta["planted_objective"])
    assert np.array_equal(tk.encode(x), tok)
    # planted does not leak into the constraint data: the instance has no row singling it out
    assert inst.m == inst.meta["n_classes"] + inst.meta["n_edges"]


def brute_force_feasible(inst):
    gof = inst.group_of()
    A = inst.A.tocsr()
    le = np.nonzero(inst.sense == LE)[0]
    edges = {(int(A.indices[A.indptr[r]]), int(A.indices[A.indptr[r] + 1])) for r in le}
    for choice in itertools.product(*[g.tolist() for g in inst.groups]):
        if all((min(u, v), max(u, v)) not in edges for u, v in itertools.combinations(choice, 2)):
            x = np.zeros(inst.n)
            x[list(choice)] = 1.0
            assert inst.verify(x)[0]
            return True
    return False


def test_infeasible_control_has_no_transversal_brute_force():
    inst = tiny("poor", seed=5, k=3, n_classes=4, infeasible=True)
    assert inst.meta["feasible_known"] is False and inst.meta["planted"] is None
    ic = inst.meta["infeasible_construction"]
    assert ic["type"] == "full_cross_pair" and len(ic["classes"]) == 2 and ic["n_cross_edges"] == 9
    i, j = ic["classes"]
    gof = inst.group_of()
    A = inst.A.tocsr()
    le = np.nonzero(inst.sense == LE)[0]
    edges = {(int(A.indices[A.indptr[r]]), int(A.indices[A.indptr[r] + 1])) for r in le}
    for u in inst.groups[i]:
        for v in inst.groups[j]:
            assert (min(u, v), max(u, v)) in edges
    assert not brute_force_feasible(inst)
    # ... while the planted sibling (same params, no cross pair) is feasible
    assert brute_force_feasible(tiny("poor", seed=5, k=3, n_classes=4, infeasible=False))


def test_friendly_degree_cap_and_haxell():
    inst = tiny("friendly", seed=1, k=8, n_classes=6)
    assert inst.meta["planted"] is None and inst.meta["feasible_known"]
    assert inst.meta["feasibility_reason"] == "haxell"
    assert inst.meta["max_deg"] <= inst.meta["deg_cap"] <= 0.4 * 8
    assert inst.meta["uniform_load"] <= 0.4
    assert brute_force_feasible(inst) if inst.n <= 60 else True


def test_same_class_edges_rejected():
    from conflict_gen import build_conflict_instance
    with pytest.raises(ValueError):
        build_conflict_instance("bad", np.array([2, 2]), np.array([[0, 1]]), np.ones(4), {})
    with pytest.raises(ValueError):
        build_conflict_instance("bad", np.array([2, 2]), np.array([[0, 2]]), np.array([1, 0, 1, 1.0]), {})


@pytest.mark.parametrize("mode", COST_MODES)
def test_cost_modes(mode):
    inst = tiny("poor", seed=11, k=6, n_classes=8, cost_mode=mode)
    assert np.all(inst.c > 0) and inst.meta["cost_mode"] == mode
    if mode != "neutral":
        deg = np.zeros(inst.n)
        A = inst.A.tocsr()
        for r in np.nonzero(inst.sense == LE)[0]:
            deg[A.indices[A.indptr[r]:A.indptr[r + 1]]] += 1
        corr = np.corrcoef(deg, inst.c)[0, 1]
        assert (corr < 0) if mode == "adversarial" else (corr > 0)


def test_sample_conflict_small_regimes_structure_and_determinism():
    for regime in REGIME_SPECS:
        a = sample_conflict(7, regime, "small")
        b = sample_conflict(7, regime, "small")
        check_structure(a)
        assert a.name == f"conflict_{regime}_small_s7"
        assert a.meta["regime"] == regime and a.meta["size"] == "small" and a.meta["seed"] == 7
        lo, hi = SIZE_SPECS["small"]["n_classes"]
        assert lo <= a.meta["n_classes"] <= hi
        klo, khi = SIZE_SPECS["small"]["k"]
        assert klo <= a.meta["k"] <= khi
        assert np.array_equal(a.A.toarray(), b.A.toarray()) and np.array_equal(a.c, b.c)
        assert a.meta == b.meta
        assert not np.array_equal(sample_conflict(8, regime, "small").c, a.c)
        if regime == "friendly":
            assert a.meta["planted"] is None and a.meta["feasible_known"]
            assert a.meta["uniform_load"] <= 0.4
        elif regime == "boundary":
            assert a.meta["planted"] is not None and a.meta["feasible_known"]
            assert a.meta["deg_cap"] <= 0.55 * a.meta["k"] + 1e-9
        if a.meta["planted"] is not None:
            x = np.zeros(a.n)
            x[a.meta["planted"]] = 1.0
            assert a.verify(x)[0]


def test_poor_regime_has_infeasible_controls():
    statuses = [sample_conflict(s, "poor", "small").meta["known_status"] for s in range(12)]
    assert set(statuses) <= {"feasible", "infeasible"}
    assert "infeasible" in statuses and "feasible" in statuses
    assert 0 < INFEASIBLE_FRAC < 1
    inf_inst = next(sample_conflict(s, "poor", "small") for s in range(12)
                    if sample_conflict(s, "poor", "small").meta["known_status"] == "infeasible")
    assert inf_inst.meta["infeasible_construction"]["type"] == "full_cross_pair"
    assert inf_inst.meta["planted"] is None and inf_inst.meta["feasible_known"] is False


def test_explicit_cost_mode_and_bad_arguments():
    inst = sample_conflict(1, "friendly", "small", cost_mode="adversarial")
    assert inst.meta["cost_mode"] == "adversarial"
    with pytest.raises(ValueError):
        sample_conflict(1, "nope", "small")
    with pytest.raises(ValueError):
        sample_conflict(1, "friendly", "huge")
    with pytest.raises(ValueError):
        ConflictParams(n_classes=3, k=2, deg_ratio=0.3, cost_mode="weird")
