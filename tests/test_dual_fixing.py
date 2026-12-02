"""Dual fixing in the propagator (`cgmde.propagate`, ``dual_fixing=True``, `ControllerConfig.dual_fixing`).

The guarantee is about OPTIMALITY: every fixing moves a variable towards its cheaper
bound only when that move can no longer violate any row, so the best feasible completion of a state
keeps its value and a state with a feasible completion is never pruned. Checked by brute force on
random small integer programs with every row sense, signed coefficients and objective signs. Plus the
two textbook cases (set cover, independent set), the default-off identity and the config plumbing.
"""
from __future__ import annotations

import itertools

import numpy as np
import pytest

from cgmde.config import ExperimentConfig, apply_overrides
from cgmde.instance import Instance
from cgmde.propagate import Propagator
from cgmde.state import PartialState
from cgmde.status import PRUNE


def _best_completion(inst: Instance, state: PartialState) -> float | None:
    """Minimum objective over the integer assignments inside the state's working bounds that verify."""
    rng = [range(int(round(state.lb_work[i])), int(round(state.ub_work[i])) + 1) for i in range(inst.n)]
    best = None
    for x in itertools.product(*rng):
        x = np.asarray(x, dtype=np.float64)
        ok, info = inst.verify(x)
        if ok and (best is None or info["objective"] < best - 1e-9):
            best = float(info["objective"])
    return best


def _random_ip(rs: np.random.Generator, n: int, m: int) -> Instance:
    rows = []
    for _ in range(m):
        k = int(rs.integers(2, n + 1))
        vs = rs.choice(n, size=k, replace=False)
        coef = {int(v): int(rs.choice([-2, -1, 1, 2, 3])) for v in vs}
        sense = str(rs.choice(["<=", ">=", "=="], p=[0.45, 0.45, 0.10]))
        rhs = int(rs.integers(-2, 4))
        rows.append((coef, sense, rhs))
    c = rs.integers(-3, 4, size=n).astype(float)
    ub = rs.choice([1, 1, 1, 2], size=n).astype(float)
    return Instance.from_rows("rand", rows, c=c, ub=ub)


def test_setcover_column_with_all_rows_covered_is_fixed_to_zero():
    # rows: r0 = {0, 1}, r1 = {1, 2}, r2 = {2, 3}. Deciding x1 = 1 covers r0 and r1
    inst = Instance.from_rows("sc", [({0: 1, 1: 1}, ">=", 1), ({1: 1, 2: 1}, ">=", 1), ({2: 1, 3: 1}, ">=", 1)],
                              c=[1, 1, 1, 1])
    for dual, expect in ((False, [-1, 1, -1, -1]), (True, [0, 1, -1, -1])):
        pr = Propagator(inst, dual_fixing=dual)
        st = PartialState(inst, inst.tokens())
        ev, _ = pr.try_block(st, [(1, 1)])          # token 1 = x1, candidate 1 = value 1
        assert ev.status != PRUNE
        vals = [int(inst.tokens().cand_values[inst.tokens().offsets[t] + st.fixed[t]]) if st.fixed[t] >= 0 else -1
                for t in range(4)]
        assert vals == expect                       # x0 only covers r0 (covered) -> 0. X2 still needed for r2
        assert pr.n_dual_fixed == (1 if dual else 0)
        if dual:
            t0 = int(inst.tokens().var_token[0])
            assert not st.decision[t0]              # an implication
            assert st.reason_ub[0]["dual_fix"] == 0 and 0 in st.reason_ub[0]["rows"]


def test_indset_vertex_whose_neighbours_are_all_zero_is_fixed_to_one():
    # path 0 - 1 - 2, maximise |S| stored as min -sum x. Deciding x1 = 0 leaves 0 and 2 unconstrained
    inst = Instance.from_rows("is", [({0: 1, 1: 1}, "<=", 1), ({1: 1, 2: 1}, "<=", 1)], c=[-1, -1, -1])
    pr = Propagator(inst, dual_fixing=True)
    st = PartialState(inst, inst.tokens())
    ev, _ = pr.try_block(st, [(1, 0)])
    assert ev.status != PRUNE
    assert st.lb_work[0] == 1 and st.lb_work[2] == 1 and pr.n_dual_fixed == 2


def test_root_call_fixes_a_free_column_and_default_off_changes_nothing():
    # x2 appears only in a <= row with a positive coefficient and costs 5: always dominated by x2 = 0
    inst = Instance.from_rows("free", [({0: 1, 1: 1}, ">=", 1), ({2: 1, 0: 1}, "<=", 2)], c=[1, 2, 5])
    off, on = PartialState(inst, inst.tokens()), PartialState(inst, inst.tokens())
    Propagator(inst).propagate(off)
    Propagator(inst, dual_fixing=True).propagate(on)
    assert off.ub_work[2] == 1 and on.ub_work[2] == 0
    assert on.ub_work[0] == 1 and on.ub_work[1] == 1           # x0 / x1 are still needed for row 0


def _decisions(rs: np.random.Generator, inst: Instance) -> list[tuple[int, int]]:
    """A random set of root-admissible decisions (token, candidate)."""
    tk = inst.tokens()
    base = PartialState(inst, tk)
    Propagator(inst).propagate(base)
    out = []
    for t in rs.permutation(tk.n_tokens)[: int(rs.integers(0, tk.n_tokens))]:
        adm = np.flatnonzero(base.adm[tk.offsets[t]:tk.offsets[t + 1]])
        if base.fixed[t] < 0 and adm.size:
            out.append((int(t), int(rs.choice(adm))))
    return out


def _decided(inst: Instance, decisions, dual: bool) -> tuple[PartialState, str]:
    st = PartialState(inst, inst.tokens())
    for t, a in decisions:
        st.fix(t, a, True, {"decision": t})
    ev = Propagator(inst, dual_fixing=dual).propagate(st)
    return st, ev.status


@pytest.mark.parametrize("seed", range(60))
def test_a_dual_pass_keeps_the_best_completion(seed):
    """Property 1 (brute force): for any decided state, propagating with dual fixing keeps the value of
    the best feasible completion, and prunes only states without one."""
    rs = np.random.default_rng(1000 + seed)
    inst = _random_ip(rs, n=int(rs.integers(4, 8)), m=int(rs.integers(2, 6)))
    for _ in range(4):
        d = _decisions(rs, inst)
        try:
            off, s_off = _decided(inst, d, False)
        except Exception:                           # the decisions contradict each other directly
            continue
        on, s_on = _decided(inst, d, True)
        best_off = None if s_off == PRUNE else _best_completion(inst, off)
        best_on = None if s_on == PRUNE else _best_completion(inst, on)
        assert best_on == best_off, (seed, d, best_off, best_on)
        if s_on != PRUNE and s_off != PRUNE:        # a restriction of the plain state
            assert np.all(on.lb_work >= off.lb_work - 1e-9) and np.all(on.ub_work <= off.ub_work + 1e-9)


@pytest.mark.parametrize("seed", range(40))
def test_incremental_dual_fixing_keeps_the_best_completion(seed):
    """Property 2 (brute force): fixings made at the root stay valid after later decisions (a guaranteed
    row stays guaranteed as domains shrink), so the dual chain state has the same best completion as the
    plain state with the same decisions."""
    rs = np.random.default_rng(5000 + seed)
    inst = _random_ip(rs, n=int(rs.integers(4, 8)), m=int(rs.integers(2, 6)))
    pr = Propagator(inst, dual_fixing=True)
    on = PartialState(inst, inst.tokens())
    if pr.propagate(on).status == PRUNE:
        assert _best_completion(inst, PartialState(inst, inst.tokens())) is None
        return
    applied = []
    for t, a in _decisions(rs, inst):
        if on.fixed[t] >= 0 or not on.is_admissible(t, a):
            continue
        ev, mark = pr.try_block(on, [(t, a)])
        if ev.status == PRUNE:
            on.rollback(mark)
            continue
        applied.append((t, a))
    off, s_off = _decided(inst, applied, False)
    best_off = None if s_off == PRUNE else _best_completion(inst, off)
    assert _best_completion(inst, on) == best_off, (seed, applied)


def test_config_flag_is_hash_neutral_and_reaches_the_chain():
    cfg = ExperimentConfig()
    assert "dual_fixing" not in cfg.hash_dict()["controller"]    # hash-neutral at its default
    on = apply_overrides(cfg, ["controller.dual_fixing=true"])
    assert on.controller.dual_fixing is True and on.config_hash() != cfg.config_hash()


def test_dual_fixings_are_implications_not_restrictions():
    """A PRUNE reached after dual fixing refutes the WHOLE task: the scope stays unrestricted."""
    inst = Instance.from_rows("sc", [({0: 1, 1: 1}, ">=", 1), ({1: 1, 2: 1}, ">=", 1), ({2: 1, 3: 1}, ">=", 1)],
                              c=[1, 1, 1, 1])
    pr = Propagator(inst, dual_fixing=True)
    st = PartialState(inst, inst.tokens())
    pr.try_block(st, [(1, 1)])
    assert st.reason_ub[0]["dual_fix"] == 0 and not st.restricted_domains
    ev, _ = pr.try_block(st, [(2, 0), (3, 0)])            # row 2 loses both supporters
    assert ev.status == PRUNE and ev.restricted_domains is False


def test_a_row_with_an_infinite_contribution_is_never_guaranteed():
    # x0 (binary, cost 1) is locked by  x0 - y >= -5 . Y continuous: minact = -ub(y)
    for ub_y, fixed in ((np.inf, False), (3.0, True)):
        inst = Instance.from_rows("inf", [({0: 1, 1: -1}, ">=", -5)], c=[1.0, 0.0], lb=[0, 0], ub=[1, ub_y],
                                  is_int=[True, False])
        st = PartialState(inst, inst.tokens())
        Propagator(inst, dual_fixing=True).propagate(st)
        assert (st.ub_work[0] == 0) == fixed, ub_y


def test_gapped_domain_is_fixed_at_its_lowest_admissible_value_and_groups_are_skipped():
    # x0 in {2, 5} (cost 1) only appears in a <= row: dominated -> 2. X1, x2 form a group (x1 + x2 == 1)
    inst = Instance.from_rows("gap", [({0: 1, 3: 1}, "<=", 9), ({1: 1, 2: 1}, "==", 1)], c=[1.0, 3.0, 1.0, 1.0],
                              lb=[2, 0, 0, 0], ub=[5, 1, 1, 1], domains=[np.array([2, 5]), None, None, None],
                              groups=[np.array([1, 2])])
    st = PartialState(inst, inst.tokens())
    pr = Propagator(inst, dual_fixing=True)
    pr.propagate(st)
    assert st.lb_work[0] == 2 and st.ub_work[0] == 2          # the admissible lower bound
    assert st.ub_work[3] == 0                                  # x3 (<= row only, cost 1) -> 0
    t_grp = int(inst.tokens().var_token[1])
    assert st.fixed[t_grp] < 0                                 # the group is never dual-fixed


def test_remask_replay_rederives_the_fixings():
    inst = Instance.from_rows("sc", [({0: 1, 1: 1}, ">=", 1), ({1: 1, 2: 1}, ">=", 1), ({2: 1, 3: 1}, ">=", 1)],
                              c=[1, 1, 1, 1])
    pr = Propagator(inst, dual_fixing=True)
    st = PartialState(inst, inst.tokens())
    pr.propagate(st)
    pr.try_block(st, [(1, 1)])
    pr.try_block(st, [(3, 1)])                                  # covers row 2 -> x2 dominated
    assert st.ub_work[0] == 0 and st.ub_work[2] == 0
    t3 = int(inst.tokens().var_token[3])
    new = st.remask([t3], pr)                                   # free x3: only x1 = 1 is replayed
    assert new.ub_work[0] == 0 and new.fixed[int(inst.tokens().var_token[2])] < 0
    assert new.reason_ub[0]["dual_fix"] == 0


def test_decode_samples_reports_dual_fixed_variables_of_the_final_state():
    from cgmde.eval.run import decode_samples
    from cgmde.generators.ecole_gen import sample
    inst = sample("setcover", 3, "default", n_rows=40, n_cols=80, density=0.1)
    base = ["controller.lp_witness_min_fixed_frac=1.0", "controller.proposal.block_cap_abs=1000000",
            "controller.proposal.block_cap_frac=0.0", "controller.proposal.reveal_policy=fixed_confidence",
            "controller.proposal.n_levels=16", "controller.proposal.source=lp"]
    off = decode_samples(inst, 3, model=None, cfg=apply_overrides(ExperimentConfig(), base), seed=0)
    on = decode_samples(inst, 3, model=None, cfg=apply_overrides(ExperimentConfig(), base + ["controller.dual_fixing=true"]),
                        seed=0)
    assert "dual_fixed" not in off and len(on["dual_fixed"]) == 3
    assert on["n_feasible"] == 3 and all(d > 0 for d in on["dual_fixed"])
