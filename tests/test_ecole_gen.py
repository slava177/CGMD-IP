"""The real-Ecole generator wrapper: determinism, sizes, and that the converted Instance is the SAME optimization
problem as Ecole's own model (equal optimum after mapping the sign back), on tiny draws of every family."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cgmde.generators import ecole_gen as EG  # noqa: E402
from cgmde.solver.scip import SCIPSettings, SCIPSolver  # noqa: E402


@pytest.mark.parametrize("family", EG.FAMILIES)
def test_deterministic_and_seed_sensitive(family):
    a, b, c = EG.sample(family, 3, "tiny"), EG.sample(family, 3, "tiny"), EG.sample(family, 4, "tiny")
    assert a.A.shape == b.A.shape and (a.A != b.A).nnz == 0
    assert np.array_equal(a.b, b.b) and np.array_equal(a.c, b.c) and np.array_equal(a.sense, b.sense)
    differs = a.A.shape != c.A.shape or (a.A != c.A).nnz > 0 or not np.array_equal(a.c, c.c)
    assert differs
    assert a.meta["family"] == family and a.meta["seed"] == 3 and a.meta["generator"] == "ecole"
    assert a.is_int.all() and np.all(a.lb == 0) and np.all(a.ub == 1)
    assert a.meta["n_ranged_split"] == 0


@pytest.mark.parametrize("family", EG.FAMILIES)
def test_same_optimum_as_ecole_model(family):
    for seed in (0, 1):
        params = EG.preset_params(family, "tiny")
        model = EG.generate_model(family, seed, **params)
        pm = model.as_pyscipopt()
        pm.hideOutput()
        pm.setParam("limits/time", 30)
        pm.optimize()
        assert pm.getStatus() == "optimal"
        ref = float(pm.getObjVal())
        inst = EG.sample(family, seed, "tiny")
        with SCIPSolver(inst, SCIPSettings(threads=1, seed=0)) as s:
            res = s.solve(30.0)
        assert res.status == "optimal"
        got = EG.original_objective(inst, res.x)
        assert abs(got - ref) <= 1e-6 * max(1.0, abs(ref)), (family, seed, got, ref)
        ok, info = inst.verify(res.x)
        assert ok, info


def test_zeng_sizes():
    sc = EG.sample("setcover", 0, "zeng")
    assert (sc.n, sc.m, sc.nnz) == (2000, 1000, 100000)
    cf = EG.sample("facility", 0, "zeng")
    assert (cf.n, cf.m) == (5050, 5151)
    ind = EG.sample("indset", 0, "zeng")
    assert ind.n == 1500 and 6200 <= ind.m <= 6500
    ca = EG.sample("auction", 0, "zeng")
    assert ca.n == 1500 and 700 <= ca.m <= 850
    assert ca.meta["obj_sign"] == -1 and ind.meta["obj_sign"] == -1 and sc.meta["obj_sign"] == 1
