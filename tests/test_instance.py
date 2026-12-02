import numpy as np
import pytest

from cgmde.instance import Instance, LE, GE, VAR_TOKEN, GROUP_TOKEN
from cgmde.status import Evidence, PASS, PRUNE, UNKNOWN
from cgmde.utils.budget import Budget, Timers


def tiny_binary():
    # min x0 + 2 x1 + 3 x2  s.t. x0 + x1 >= 1, x1 + x2 <= 1, x0 - x2 <= 0
    return Instance.from_rows("tiny", [({0: 1, 1: 1}, ">=", 1), ({1: 1, 2: 1}, "<=", 1),
                                       ({0: 1, 2: -1}, "<=", 0)], c=[1, 2, 3])


def test_from_rows_and_views():
    inst = tiny_binary()
    assert inst.n == 3 and inst.m == 3 and inst.nnz == 6
    assert list(inst.sense) == [GE, LE, LE]
    assert inst.is_pure_ip
    tk = inst.tokens()
    assert tk.n_tokens == 3 and all(tk.kind == VAR_TOKEN)
    assert tk.cands(0).tolist() == [0, 1]


def test_verify_feasible_and_infeasible():
    inst = tiny_binary()
    ok, info = inst.verify(np.array([1.0, 0.0, 1.0]))   # x0=1 needs x2>=1. X1+x2=1 ok. X0+x1=1 ok
    assert ok and info["objective"] == 4.0
    ok, info = inst.verify(np.array([1.0, 0.0, 0.0]))   # x0 - x2 = 1 > 0
    assert not ok and info["reason"] == "rows_violated"
    ok, info = inst.verify(np.array([0.5, 0.5, 0.0]))
    assert not ok and info["reason"] == "not_integral"
    ok, info = inst.verify(np.array([1.0, 0.0, 1.0]), tau=3.5)
    assert not ok and info["reason"] == "above_cutoff" and info["feasible"]


def test_noninterval_domain_membership():
    # domain {0,2}: value 1 is integral but not a member
    inst = Instance.from_rows("dom", [({0: 1}, "<=", 2)], c=[1.0], lb=[0], ub=[2],
                              is_int=[True], domains=[np.array([0, 2])])
    assert inst.domain(0).tolist() == [0, 2]
    ok, info = inst.verify(np.array([1.0]))
    assert not ok and info["reason"] == "out_of_domain"
    ok, _ = inst.verify(np.array([2.0]))
    assert ok


def test_group_tokens_encode_decode():
    # two jobs, alternatives {0,1,2} and {3,4}. Sum==1 rows. Conflict 1+3<=1
    rows = [({0: 1, 1: 1, 2: 1}, "==", 1), ({3: 1, 4: 1}, "==", 1), ({1: 1, 3: 1}, "<=", 1)]
    inst = Instance.from_rows("grp", rows, c=[1, 2, 3, 1, 5],
                              groups=[np.array([0, 1, 2]), np.array([3, 4])])
    tk = inst.tokens()
    assert tk.n_tokens == 2 and all(tk.kind == GROUP_TOKEN)
    assert tk.var_token.tolist() == [0, 0, 0, 1, 1]
    x = np.array([0, 1, 0, 0, 1.0])
    tok = tk.encode(x)
    assert tok.tolist() == [1, 1]
    x2 = tk.decode(tok, np.zeros(5))
    assert np.array_equal(x, x2)
    partial = tk.decode(np.array([2, -1]), np.zeros(5))
    assert partial.tolist() == [0, 0, 1, 0, 0]
    with pytest.raises(ValueError):
        tk.encode(np.array([1, 1, 0, 0, 1.0]))


def test_mixed_integer_verify_and_domains():
    # x0 binary, x1 integer in [0,3], x2 continuous in [0, 10]. X0 + x1 - x2 <= 0.5
    inst = Instance.from_rows("milp", [({0: 1, 1: 1, 2: -1}, "<=", 0.5)], c=[1, 1, 0.1],
                              lb=[0, 0, 0], ub=[1, 3, 10], is_int=[True, True, False])
    assert inst.domain(1).tolist() == [0, 1, 2, 3]
    tk = inst.tokens()
    assert tk.n_tokens == 2 and tk.var_token.tolist() == [0, 1, -1]
    ok, info = inst.verify(np.array([1.0, 3.0, 3.5]))
    assert ok
    ok, info = inst.verify(np.array([1.0, 3.0, 11.0]))
    assert not ok and info["reason"] == "continuous_out_of_bounds"
    with pytest.raises(ValueError):
        inst.domain(2)


def test_npz_roundtrip(tmp_path):
    rows = [({0: 1, 1: 1, 2: 1}, "==", 1), ({3: 1}, "<=", 2), ({1: 1, 3: 1}, "<=", 1)]
    inst = Instance.from_rows("rt", rows, c=[1, 2, 3, 0.5], lb=[0, 0, 0, 0], ub=[1, 1, 1, 2],
                              is_int=[True, True, True, True],
                              domains=[None, None, None, np.array([0, 2])],
                              groups=[np.array([0, 1, 2])], meta={"family": "test", "seed": 7})
    p = str(tmp_path / "inst.npz")
    inst.save_npz(p)
    back = Instance.load_npz(p)
    assert back.name == "rt" and back.n == 4 and back.m == 3
    assert np.allclose(back.A.toarray(), inst.A.toarray())
    assert back.domains[3].tolist() == [0, 2] and back.domains[0] is None
    assert len(back.groups) == 1 and back.groups[0].tolist() == [0, 1, 2]
    assert back.meta == {"family": "test", "seed": 7}
    assert back.tokens().n_tokens == 2


def test_validation_errors():
    with pytest.raises(ValueError):
        Instance.from_rows("bad", [({0: 1}, "<=", 1)], c=[1], lb=[1], ub=[0])
    with pytest.raises(ValueError):
        Instance.from_rows("bad", [({0: 1, 1: 1}, "==", 1)], c=[1, 1],
                           groups=[np.array([0, 1]), np.array([1])])


def test_evidence_and_budget():
    e = Evidence(PRUNE, reason="row", cutoff=None, implicated=[3])
    assert not e.ok and e.status == "PRUNE"
    with pytest.raises(ValueError):
        Evidence("MAYBE")
    b = Budget(10.0)
    assert 0 <= b.spent() < 1 and b.ok()
    t = Timers()
    with t.track("lp"):
        pass
    assert t.calls["lp"] == 1 and t.asdict()["n_lp"] == 1
    assert PASS == "PASS" and UNKNOWN == "UNKNOWN"
