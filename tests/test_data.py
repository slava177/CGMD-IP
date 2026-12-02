import json
import math
import os
import types
from dataclasses import dataclass

import numpy as np
import pytest

from cgmde.instance import Instance
import conflict_gen as conflict
from cgmde.generators import ecole_gen as ecole
from cgmde.data.pool import (SolutionPool, dedup_by_integer_assignment, harvest_pool, perturbed_objective,
                            pool_dtype, quality_weights, select_diverse)
from cgmde.data import dataset as ds
from cgmde.data.dataset import Dataset, read_manifest, update_manifest, write_instance



def tiny_setcover(seed=1):
    return ecole.sample("setcover", seed, n_rows=30, n_cols=60, density=0.1, max_coef=20)


def cover_instance():
    # min x0 + 2 x1 + 3 x2 + 4 x3  s.t.  x0 + x1 + x2 + x3 >= 1   (feasible <=> not all zero)
    return Instance.from_rows("cover4", [({0: 1, 1: 1, 2: 1, 3: 1}, ">=", 1)], c=[1, 2, 3, 4])


def bits(s: str) -> np.ndarray:
    return np.array([int(ch) for ch in s], dtype=np.float64)


# ---------------------------------------------------------------------------
# quality weights
def test_quality_weights_hand_computed_example():
    objs = np.array([10.0, 11.0, 12.0, 14.0])          # d = [0, 1, 2, 4], median 1.5 -> s = 1.5
    e = [math.exp(-2.0 * d / 1.5) for d in (0.0, 1.0, 2.0, 4.0)]
    soft = [v / sum(e) for v in e]
    expected = np.array([0.2 / 4 + 0.8 * s for s in soft])
    w = quality_weights(objs, rho=0.2, beta=2.0)
    assert w.shape == (4,) and abs(w.sum() - 1.0) < 1e-12
    assert np.allclose(w, expected / expected.sum(), atol=1e-12)
    assert np.allclose(w, [0.64795, 0.20762, 0.09155, 0.05289], atol=2e-5)    # literal check
    assert np.all(np.diff(w) < 0)                                             # better objective -> heavier

    # clamped scale: median |F - Fmin| < 1 -> s = 1
    objs2 = np.array([3.0, 3.2, 3.5])
    e2 = [math.exp(-2.0 * d) for d in (0.0, 0.2, 0.5)]
    soft2 = np.array(e2) / sum(e2)
    assert np.allclose(quality_weights(objs2), 0.2 / 3 + 0.8 * soft2, atol=1e-12)
    # permutation equivariance
    perm = np.array([2, 0, 3, 1])
    assert np.allclose(quality_weights(objs[perm]), w[perm])


def test_quality_weights_limits_and_robustness():
    objs = np.array([5.0, 1.0, 3.0, 100.0, 2.0])
    assert np.allclose(quality_weights(objs, rho=1.0), 0.2)
    assert np.allclose(quality_weights(objs, beta=0.0), 0.2)
    assert np.allclose(quality_weights(np.full(7, 42.0)), 1 / 7)
    assert np.allclose(quality_weights(np.array([-3.0])), [1.0])
    huge = np.array([0.0, 1e300, -1e300, 1e-300, 5e299])
    w = quality_weights(huge)
    assert np.all(np.isfinite(w)) and abs(w.sum() - 1.0) < 1e-12 and np.all(w >= 0)
    assert np.argmax(w) == 2                                                   # the minimum dominates
    # the scale adapts: with two members median|F - Fmin| is half the range, so the worse member
    # always gets softmax weight exp(-2 beta) / (1 + exp(-2 beta)) whatever the range
    w2 = quality_weights(np.array([0.0, 1e12]), rho=0.0)
    assert np.allclose(w2, [1 / (1 + math.exp(-4.0)), math.exp(-4.0) / (1 + math.exp(-4.0))])
    # a far outlier with a small median scale (s clamps to 1) gets exactly zero weight, no NaN
    w0 = quality_weights(np.array([0.0, 1e-3, 1e12]), rho=0.0)
    assert w0[2] == 0.0 and abs(w0.sum() - 1.0) < 1e-12 and w0[0] > w0[1] > 0
    assert quality_weights(np.zeros(0)).shape == (0,)
    with pytest.raises(ValueError):
        quality_weights(objs, rho=1.5)
    with pytest.raises(ValueError):
        quality_weights(objs, beta=-1.0)
    with pytest.raises(ValueError):
        quality_weights(np.array([1.0, np.inf]))


# ---------------------------------------------------------------------------
# dedup / diversity
def test_dedup_keeps_best_objective_per_integer_assignment():
    X = np.array([bits("101"), bits("011"), bits("101"), bits("110"), bits("011")])
    objs = np.array([5.0, 3.0, 4.0, 9.0, 3.0])
    keep = dedup_by_integer_assignment(X, objs)
    assert keep.tolist() == [1, 2, 3]                 # 011 -> first of the tie (idx 1), 101 -> idx 2 (obj 4 < 5)
    assert np.all(np.diff(objs[keep]) >= 0)
    # only integer columns form the key. The best recourse travels with it
    Xm = np.array([[1.0, 0.0, 0.37], [1.0, 0.0, 0.12], [0.0, 1.0, 0.5]])
    keep_m = dedup_by_integer_assignment(Xm, np.array([2.0, 1.5, 7.0]), int_idx=np.array([0, 1]))
    assert keep_m.tolist() == [1, 2]
    assert dedup_by_integer_assignment(np.zeros((0, 3)), np.zeros(0)).shape == (0,)


def test_select_diverse_keeps_best_and_far_members():
    X = np.array([bits("111000"), bits("111100"), bits("000111"), bits("110000")])
    objs = np.array([5.0, 6.0, 7.0, 4.0])
    assert select_diverse(X, objs, 1).tolist() == [3]
    assert select_diverse(X, objs, 2).tolist() == [3, 2]          # farthest from the best (Hamming 5)
    assert select_diverse(X, objs, 3).tolist() == [3, 2, 1]       # then max-min distance 2
    assert select_diverse(X, objs, 4).tolist() == [3, 2, 1, 0]    # n_target >= P: all, in greedy order
    assert select_diverse(X, objs, 10).tolist() == [3, 2, 1, 0]
    # duplicates are never selected: selection stops when the max-min distance is 0
    Xd = np.array([bits("1010"), bits("1010"), bits("1010")])
    assert select_diverse(Xd, np.array([2.0, 1.0, 3.0]), 3).tolist() == [1]
    assert select_diverse(X, objs, 0).shape == (0,)


# ---------------------------------------------------------------------------
# SolutionPool io
def test_solution_pool_roundtrip(tmp_path):
    X = np.array([[1, 0, 1, 0], [0, 1, 1, 1]], dtype=np.int8)
    pool = SolutionPool(X, [4.0, 9.5], ["pool", "perturb:2"], ref_status="feasible", ref_obj=4.0,
                        dual_bound=-math.inf, effort_s=1.25, meta={"a": 1, "nested": {"b": [1, 2]}})
    p = tmp_path / "x.pool.npz"
    pool.save(p)
    back = SolutionPool.load(p)
    assert back.X.dtype == np.int8 and np.array_equal(back.X, X)
    assert back.objs.dtype == np.float64 and back.objs.tolist() == [4.0, 9.5]
    assert back.source == ["pool", "perturb:2"] and back.ref_status == "feasible"
    assert back.ref_obj == 4.0 and back.dual_bound == -math.inf and back.effort_s == 1.25
    assert back.meta == {"a": 1, "nested": {"b": [1, 2]}}
    assert len(back) == 2 and back.n_vars == 4 and back.best_index() == 0
    x, o = back.best()
    assert o == 4.0 and x.dtype == np.float64
    assert not any(name.startswith(".tmp-") for name in os.listdir(tmp_path))
    # empty pool (e.g. a proven infeasible instance) survives too
    empty = SolutionPool(np.zeros((0, 5), np.int8), np.zeros(0), [], ref_status="infeasible", dual_bound=math.inf)
    empty.save(tmp_path / "e.pool.npz")
    e2 = SolutionPool.load(tmp_path / "e.pool.npz")
    assert len(e2) == 0 and e2.X.shape == (0, 5) and e2.ref_status == "infeasible" and e2.dual_bound == math.inf
    assert e2.ref_obj is None
    with pytest.raises(ValueError):
        SolutionPool(X, [1.0], ["pool", "pool"])
    with pytest.raises(ValueError):
        SolutionPool(X, [1.0, 2.0], ["pool"])
    # verify_against also catches wrong objectives
    inst = cover_instance()
    good = SolutionPool(np.array([[1, 0, 0, 0], [0, 0, 0, 0]], np.int8), [1.0, 0.0], ["given"] * 2)
    assert good.verify_against(inst).tolist() == [True, False]
    wrong = SolutionPool(np.array([[1, 0, 0, 0]], np.int8), [2.0], ["given"])
    assert wrong.verify_against(inst).tolist() == [False]
    assert pool_dtype(inst) == np.int8


# ---------------------------------------------------------------------------
# dataset format
def test_dataset_roundtrip_and_manifest(tmp_path):
    root = tmp_path / "data"
    sc = tiny_setcover(1)
    ones = np.ones(sc.n)
    ok, info = sc.verify(ones)
    assert ok
    pool_sc = SolutionPool(ones[None, :].astype(np.int8), [info["objective"]], ["given"], "feasible",
                           info["objective"], -math.inf, 0.0, {"note": "all ones"})
    cf = conflict.sample_conflict(3, "friendly", "small")
    sc2 = tiny_setcover(2)          # no pool

    write_instance(root, "setcover", "train", sc, pool_sc)
    write_instance(root, "setcover", "train", sc2, None)
    write_instance(root, "conflict", "train", cf, None)
    assert (root / "setcover" / "train" / f"{sc.name}.npz").exists()
    assert (root / "setcover" / "train" / f"{sc.name}.pool.npz").exists()
    assert not (root / "setcover" / "train" / f"{sc2.name}.pool.npz").exists()
    assert not any(n.startswith(".tmp-") for n in os.listdir(root / "setcover" / "train"))

    update_manifest(root, "setcover", "train", names=[sc.name, sc2.name], seeds=[1, 2],
                    generator={"module": "cgmde.generators.ecole", "preset": "default",
                               "parameters": sc.meta["parameters"]},
                    harvest={"n_target": 1, "time_limit": 0.0})
    update_manifest(root, "conflict", "train", names=[cf.name], generator={"regime": "friendly"})
    m = read_manifest(root)
    assert m["format_version"] == ds.MANIFEST_FORMAT_VERSION and "updated" in m and "created" in m
    assert sorted(m["families"]) == ["conflict", "setcover"]
    fam = m["families"]["setcover"]
    assert fam["splits"]["train"]["names"] == [sc.name, sc2.name]
    assert fam["splits"]["train"]["seeds"] == [1, 2]
    assert fam["generator"]["parameters"]["n_rows"] == 30 and fam["harvest"]["n_target"] == 1
    with open(root / "manifest.json") as fh:
        json.load(fh)                                              # plain JSON on disk

    d = Dataset(root, "setcover", "train", cache_size=1)
    assert d.names == [sc.name, sc2.name] and len(d) == 2 and d.names_from_manifest
    inst, pool = d.load(0)
    assert inst.name == sc.name and inst.n == 60 and pool is not None and len(pool) == 1
    assert np.array_equal(pool.X[0], np.ones(60, np.int8)) and pool.meta == {"note": "all ones"}
    assert d.cached == 1
    inst2, pool2 = d[1]
    assert inst2.name == sc2.name and pool2 is None and d.cached == 1        # bounded cache
    assert d.load(1)[0] is inst2                                             # cache hit returns the same object
    items = list(d)
    assert [i.name for i, _ in items] == [sc.name, sc2.name]
    dc = Dataset(root, "conflict", "train")
    inst_c, _ = dc.load(0)
    assert len(inst_c.groups) == len(cf.groups) and inst_c.meta["planted"] == cf.meta["planted"]
    with pytest.raises(IndexError):
        d.load(2)


def test_manifest_update_merges_and_replaces(tmp_path):
    root = tmp_path / "root"
    update_manifest(root, "fam", "train", names=["a", "b"], generator={"p": {"x": 1, "y": 2}})
    update_manifest(root, "fam", "train", names=["b", "c"], generator={"p": {"y": 3}}, harvest={"tl": 5})
    m = read_manifest(root)
    sp = m["families"]["fam"]["splits"]["train"]
    assert sp["names"] == ["a", "b", "c"]
    assert m["families"]["fam"]["generator"] == {"p": {"x": 1, "y": 3}}
    assert m["families"]["fam"]["harvest"] == {"tl": 5}
    update_manifest(root, "fam", "val", names=["v1"], extra={"n": 1})
    update_manifest(root, "fam", "train", names=["z"], replace_names=True)
    m = read_manifest(root)
    assert m["families"]["fam"]["splits"]["train"]["names"] == ["z"]
    assert m["families"]["fam"]["splits"]["val"] == {"names": ["v1"], "seeds": None, "extra": {"n": 1}}
    assert ds.list_splits(root, "fam") == ["train", "val"] and ds.list_families(root) == ["fam"]
    assert ds.manifest_names(root, "fam", "test") is None
    # a split that is on disk but not in the manifest falls back to a directory scan
    inst = cover_instance()
    write_instance(root, "fam", "test", inst, None)
    d = Dataset(root, "fam", "test")
    assert not d.names_from_manifest and d.names == ["cover4"]
    assert set(ds.list_splits(root, "fam")) == {"train", "val", "test"}
    with pytest.raises(FileExistsError):
        write_instance(root, "fam", "test", inst, None, overwrite=False)


# ---------------------------------------------------------------------------
# harvest_pool with a deterministic stand-in solver (no SCIP needed)
@dataclass
class FakeSettings:
    seed: int = 0
    threads: int = 1


class FakeSolver:
    """Implements the SCIPSolver interface with canned results."""

    calls: list = []
    closed: int = 0
    infeasible_main = False

    def __init__(self, inst, settings):
        self.inst, self.settings = inst, settings

    def _res(self, status, pool, x=None, dual=-math.inf, wall=0.25):
        return types.SimpleNamespace(status=status, x=x, obj=None if x is None else float(self.inst.c @ x),
                                     dual_bound=dual, wall=wall, n_nodes=1, scip_status=status, pool=pool,
                                     warm_accepted=None)

    def solve(self, time_limit, lb=None, ub=None, cutoff=None, warm=None, collect_pool=False, obj_override=None):
        FakeSolver.calls.append({"seed": self.settings.seed, "time_limit": time_limit, "warm": warm,
                                 "perturbed": obj_override is not None, "collect_pool": collect_pool})
        assert collect_pool
        if obj_override is None and self.settings.seed == 0:                     # main solve
            if FakeSolver.infeasible_main:
                return self._res("infeasible", [], None, 1e20)           # SCIP's infinity -> +inf
            pool = [(bits("1000"), 1.0), (bits("0100"), 2.0), (bits("0000"), 0.0), (bits("1000"), 1.0)]
            return self._res("feasible", pool, bits("1000"), 0.5)
        if obj_override is not None:                                              # perturbation rounds
            k = sum(1 for c in FakeSolver.calls if c["perturbed"])
            x = bits("0010") if k == 1 else bits("1111")
            return self._res("optimal", [(x, float(obj_override @ x))], None, -1e9, wall=0.1)
        x = bits("0001") if self.settings.seed == 1 else bits("1100")             # extra seeds
        return self._res("optimal", [(x, float(self.inst.c @ x))], None, 0.9 if self.settings.seed == 1 else 0.7)

    def close(self):
        FakeSolver.closed += 1


def _reset_fake():
    FakeSolver.calls = []
    FakeSolver.closed = 0
    FakeSolver.infeasible_main = False


def test_harvest_pool_with_stand_in_solver():
    _reset_fake()
    inst = cover_instance()
    pool = harvest_pool(inst, n_target=4, time_limit=8.0, rng=np.random.default_rng(0), settings=FakeSettings(),
                        perturb_rounds=2, perturb_frac=0.3, extra_seeds=2, solver_factory=FakeSolver)
    assert [tuple(r) for r in pool.X.tolist()] == [(1, 0, 0, 0), (0, 1, 0, 0), (0, 0, 1, 0), (1, 1, 1, 1)]
    assert pool.objs.tolist() == [1.0, 2.0, 3.0, 10.0] and pool.X.dtype == np.int8
    assert pool.source == ["pool", "pool", "perturb:1", "perturb:2"]
    assert pool.verify_against(inst).all()
    assert pool.ref_status == "feasible" and pool.ref_obj == 1.0
    assert pool.dual_bound == 0.9                                  # max over main and seed solves, never perturbed
    assert abs(pool.effort_s - (0.25 + 0.1 + 0.1 + 0.25 + 0.25)) < 1e-12
    m = pool.meta
    assert m["n_candidates"] == 9 and m["n_failed_verify"] == 1 and m["n_verified"] == 8
    assert m["n_unique"] == 6 and m["n_after_quality"] == 6 and m["n_selected"] == 4
    assert m["per_source"] == {"pool": 2, "perturb:1": 1, "perturb:2": 1}
    assert [s["kind"] for s in m["solves"]] == ["main", "perturb:1", "perturb:2", "seed:1", "seed:2"]
    assert m["settings"] == {"seed": 0, "threads": 1} and m["harvest"]["n_target"] == 4
    # solver interaction: main gets main_frac * time_limit, perturbations are warm-started from the best
    # verified solution, extra seeds use settings.seed + k, every solver is closed
    calls = FakeSolver.calls
    assert len(calls) == 5 and calls[0]["time_limit"] == 4.0 and calls[0]["warm"] is None
    assert calls[1]["perturbed"] and np.array_equal(calls[1]["warm"], bits("1000"))
    # the unused main budget rolls over: (8 - 0.25) / 4 for the first secondary, then (8 - 0.35) / 3, ...
    assert abs(calls[1]["time_limit"] - 7.75 / 4) < 1e-9 and abs(calls[2]["time_limit"] - 7.65 / 3) < 1e-9
    assert [c["seed"] for c in calls] == [0, 0, 0, 1, 2]
    assert all(0 < c["time_limit"] <= 8.0 for c in calls) and FakeSolver.closed == 3

    # quality filter: keep obj <= F_min + tol * max(1, |F_min|)
    _reset_fake()
    pool_q = harvest_pool(inst, 10, 8.0, np.random.default_rng(0), FakeSettings(), 2, 0.3, 2, quality_tol=1.5,
                          solver_factory=FakeSolver)
    assert pool_q.objs.tolist() == [1.0, 2.0] and pool_q.meta["n_after_quality"] == 2

    # a proven infeasible main solve: empty pool, no secondary solves
    _reset_fake()
    FakeSolver.infeasible_main = True
    pool_i = harvest_pool(inst, 4, 2.0, np.random.default_rng(0), FakeSettings(), 2, 0.3, 2, solver_factory=FakeSolver)
    assert len(pool_i) == 0 and pool_i.X.shape == (0, 4) and pool_i.ref_status == "infeasible"
    assert pool_i.ref_obj is None and pool_i.dual_bound == math.inf and len(FakeSolver.calls) == 1
    _reset_fake()
    with pytest.raises(TypeError):
        harvest_pool(inst, 4, 2.0, 0, FakeSettings(), solver_factory=FakeSolver)   # rng must be a Generator


def test_perturbed_objective_is_deterministic_and_sign_preserving():
    c = np.array([1.0, -2.0, 0.0, 5.0])
    a = perturbed_objective(c, np.random.default_rng(3), 0.3)
    b = perturbed_objective(c, np.random.default_rng(3), 0.3)
    assert np.array_equal(a, b) and a.shape == c.shape
    assert np.sign(a[[0, 1, 3]]).tolist() == [1.0, -1.0, 1.0]
    assert np.all(np.abs(a[[0, 1, 3]] / c[[0, 1, 3]] - 1.0) <= 0.3 + 1e-12)
    assert a[2] != 0.0 and abs(a[2]) <= 0.3 * 2.0                       # zero coefficient gets a direction


def test_harvest_pool_real_scip_on_tiny_setcover():
    pytest.importorskip("pyscipopt")
    from cgmde.solver.scip import SCIPSettings
    inst = tiny_setcover(1)
    pool = harvest_pool(inst, n_target=8, time_limit=2.0, rng=np.random.default_rng(0),
                        settings=SCIPSettings(seed=0), perturb_rounds=2, extra_seeds=1)
    assert len(pool) >= 2, pool.meta
    assert np.all(np.diff(pool.objs) >= 0) and pool.X.dtype == np.int8
    assert pool.verify_against(inst).all()
    assert pool.ref_status in ("optimal", "feasible") and pool.ref_obj == pool.objs[0]
    assert pool.dual_bound <= pool.objs[0] + 1e-6
    assert len({tuple(r) for r in pool.X.tolist()}) == len(pool)      # distinct assignments
    assert pool.effort_s > 0 and pool.meta["n_failed_verify"] == 0
