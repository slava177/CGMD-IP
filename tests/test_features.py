"""Tests for cgmde.features: static / dynamic bipartite graph features.

Deterministic, CPU-only, tiny instances (setcover 20x40, one conflict 'small'
instance, hand-made mixed and group instances).  Hand-computed expectations
follow the column definitions in the module docstring of ``cgmde.features``.
"""
from __future__ import annotations

import warnings

import numpy as np
import pytest
import torch

from cgmde.features import (CAND_FEATURE_NAMES, EDGE_FEATURE_NAMES, FEATURE_CLIP, GLOBAL_FEATURE_NAMES,
                           FeatureConfig, StaticFeatures, build_graph_dict, build_static, con_feature_names,
                           encode_solution, feature_widths, root_lp, row_activity_bounds, var_feature_names)
import conflict_gen as conflict
from cgmde.generators import ecole_gen as ecole
from cgmde.instance import GE, GROUP_TOKEN, LE, VAR_TOKEN, Instance
from cgmde.model.batch import GraphBatch
from cgmde.model.denoiser import Denoiser, DenoiserConfig
from cgmde.state import PartialState

CFG = FeatureConfig()


# ---------------------------------------------------------------------------
# instances
# ---------------------------------------------------------------------------
@pytest.fixture(scope="module")
def setcover() -> Instance:
    return ecole.sample("setcover", 1, n_rows=20, n_cols=40, density=0.15)


@pytest.fixture(scope="module")
def conflict_small() -> Instance:
    return conflict.sample_conflict(3, "friendly", "small")


def mixed_instance() -> Instance:
    """Binary x0, gapped integer x1 in {0, 2, 5}, continuous x2 in [0, 10].

    Rows: x0 + 2 x1 + 1.5 x2 <= 9 | x0 + x1 >= 1 | 2 x1 - x2 == 2.  The only
    integer-feasible choice is x1 = 2 (x2 = 2), and x = (1, 2, 2) is feasible.
    """
    return Instance.from_rows(
        "mixed", [({0: 1.0, 1: 2.0, 2: 1.5}, "<=", 9.0), ({0: 1.0, 1: 1.0}, ">=", 1.0), ({1: 2.0, 2: -1.0}, "==", 2.0)],
        c=[1.0, -2.0, 0.5], lb=[0.0, 0.0, 0.0], ub=[1.0, 5.0, 10.0], is_int=[True, True, False],
        domains=[None, np.array([0, 2, 5]), None])


def group_instance() -> Instance:
    """Two categorical groups {0,1,2} and {3,4,5} (sum == 1 rows) and one conflict row y0 + y3 <= 1."""
    return Instance.from_rows(
        "groups", [({0: 1, 1: 1, 2: 1}, "==", 1), ({3: 1, 4: 1, 5: 1}, "==", 1), ({0: 1, 3: 1}, "<=", 1)],
        c=[3.0, 1.0, 2.0, 1.0, 4.0, 2.0], groups=[np.array([0, 1, 2]), np.array([3, 4, 5])])


def tiny_row_instance() -> Instance:
    """One row 2 x0 + 3 x1 + x2 <= 4 over three binaries (row_scale 3)."""
    return Instance.from_rows("tiny", [({0: 2.0, 1: 3.0, 2: 1.0}, "<=", 4.0)], c=[1.0, 1.0, 1.0])


def conflict_solution(inst: Instance) -> np.ndarray:
    """A verified feasible assignment of a conflict instance (greedy transversal, deterministic).

    Groups are processed in order. Each takes its first alternative that shares no
    conflict row (an LE row) with an already selected variable.  Raises if the
    greedy pass fails or the result does not verify (the 'friendly' regime is
    sparse enough for it to succeed).
    """
    A = inst.A.tocsc()
    le_rows = set(np.flatnonzero(inst.sense == LE).tolist())
    blocked = np.zeros(inst.n, dtype=bool)
    x = np.zeros(inst.n)
    for g in inst.groups:
        free = [v for v in g if not blocked[v]]
        if not free:
            raise RuntimeError("greedy transversal failed")
        v = free[0]
        x[v] = 1.0
        for j in A.indices[A.indptr[v]:A.indptr[v + 1]]:
            if j in le_rows:
                blocked[inst.A.indices[inst.A.indptr[j]:inst.A.indptr[j + 1]]] = True
    ok, info = inst.verify(x)
    if not ok:
        raise RuntimeError(f"greedy transversal not feasible: {info.get('reason')}")
    return x


def col(names: list[str], name: str) -> int:
    return names.index(name)


def check_bounded(graph: dict) -> None:
    for key in ("var_feat", "con_feat", "edge_feat", "cand_feat", "global_feat"):
        arr = np.asarray(graph[key], dtype=np.float64)
        assert np.all(np.isfinite(arr)), key
        assert np.all(np.abs(arr) <= FEATURE_CLIP + 1e-6), key


def assert_graph_equal(g1: dict, g2: dict) -> None:
    assert set(g1) == set(g2)
    for k in g1:
        assert np.array_equal(np.asarray(g1[k]), np.asarray(g2[k])), k


# ---------------------------------------------------------------------------
# widths and shapes
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("cfg", [FeatureConfig(), FeatureConfig(lp_features=False),
                                 FeatureConfig(dynamic_row_features=False),
                                 FeatureConfig(lp_features=False, dynamic_row_features=False, use_global=True)])
def test_widths_are_programmatic_and_consistent(cfg, setcover, conflict_small):
    w = feature_widths(cfg)
    assert w == {"F_var": len(var_feature_names(cfg)), "F_con": len(con_feature_names(cfg)),
                 "F_edge": len(EDGE_FEATURE_NAMES), "F_cand": len(CAND_FEATURE_NAMES),
                 "F_global": len(GLOBAL_FEATURE_NAMES)}
    assert set(w) == {"F_var", "F_con", "F_edge", "F_cand", "F_global"}
    for inst in (setcover, conflict_small, mixed_instance()):
        lp = root_lp(inst)
        st = build_static(inst, cfg, *(lp if lp is not None else (None, None, None)))
        assert isinstance(st, StaticFeatures) and st.widths() == w
        tk = inst.tokens()
        n_cand = int(tk.offsets[-1])
        assert st.var_static.shape == (inst.n, w["F_var"] - 4)
        assert st.edge_feat.shape == (inst.nnz, w["F_edge"])
        assert st.cand_feat_static.shape == (n_cand, w["F_cand"])
        assert st.edge_var.shape == st.edge_con.shape == (inst.nnz,)
        assert st.cand_tok.shape == st.cand_var.shape == (n_cand,)
        g = build_graph_dict(st, PartialState(inst), cfg=cfg)
        assert g["var_feat"].shape == (inst.n, w["F_var"]) and g["var_feat"].dtype == np.float32
        assert g["con_feat"].shape == (inst.m, w["F_con"]) and g["con_feat"].dtype == np.float32
        assert g["edge_feat"].shape == (inst.nnz, w["F_edge"])
        assert g["cand_feat"].shape == (n_cand, w["F_cand"])
        assert g["global_feat"].shape == (w["F_global"],)
        assert g["tok_kind"].shape == g["tok_masked"].shape == (tk.n_tokens,)
        assert g["cand_admissible"].shape == (n_cand,) and g["cand_admissible"].dtype == bool
        assert "target" not in g and "loss_weight" not in g            # inference path: defaults in collate
        check_bounded(g)


def test_lp_feature_toggle_removes_lp_columns(setcover):
    lp = root_lp(setcover)
    assert lp is not None
    on = build_static(setcover, FeatureConfig(lp_features=True), *lp)
    off = build_static(setcover, FeatureConfig(lp_features=False), *lp)     # LP arrays are ignored
    n_lp_var = sum(nm.startswith("lp_") for nm in var_feature_names(CFG))
    n_lp_con = sum(nm.startswith("lp_") for nm in con_feature_names(CFG))
    assert n_lp_var == 6 and n_lp_con == 3
    assert on.F_var - off.F_var == n_lp_var and on.F_con - off.F_con == n_lp_con
    assert not any(nm.startswith("lp_") for nm in var_feature_names(FeatureConfig(lp_features=False)))
    assert not any(nm.startswith("lp_") for nm in con_feature_names(FeatureConfig(lp_features=False)))
    # without LP arrays the LP block is present but zero, with lp_present = 0
    no_lp = build_static(setcover, CFG)
    names = var_feature_names(CFG)
    assert not no_lp.has_lp
    for nm in ("lp_value", "lp_frac", "lp_reduced", "lp_at_lb", "lp_at_ub", "lp_present"):
        assert np.all(no_lp.var_static[:, col(names, nm)] == 0)
    assert np.all(on.var_static[:, col(names, "lp_present")] == 1)
    cn = con_feature_names(CFG)
    assert np.all(no_lp.con_static[:, col(cn, "lp_present")] == 0) and np.all(on.con_static[:, col(cn, "lp_present")] == 1)
    # a mismatching cfg at graph time is rejected
    with pytest.raises(ValueError):
        build_graph_dict(off, PartialState(setcover), cfg=FeatureConfig(lp_features=True))


def test_edge_layout_is_csr_order(setcover):
    st = build_static(setcover, CFG)
    A = setcover.A
    assert np.array_equal(st.edge_var, A.indices)
    assert np.array_equal(st.edge_con, np.repeat(np.arange(setcover.m), np.diff(A.indptr)))
    assert np.all(np.diff(st.edge_con) >= 0)


# ---------------------------------------------------------------------------
# GraphBatch / Denoiser integration
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("use_global", [False, True])
def test_graphbatch_collate_and_denoiser_forward(setcover, conflict_small, use_global):
    cfg = FeatureConfig(use_global=use_global)
    rng = np.random.default_rng(0)
    # training-path graph (setcover, clean solution = all ones)
    st1 = build_static(setcover, cfg, *root_lp(setcover))
    T1 = setcover.tokens().n_tokens
    mask = rng.random(T1) < 0.5
    mask[0] = True
    g1 = build_graph_dict(st1, tok_mask=mask, x_visible=np.ones(setcover.n),
                          loss_weight=np.where(mask, 0.7, 0.0), cfg=cfg)
    # inference-path graph (conflict, two decisions)
    st2 = build_static(conflict_small, cfg, *root_lp(conflict_small))
    state = PartialState(conflict_small)
    state.fix(0, 2, True, {"decision": 0})
    state.fix(5, 1, True, {"decision": 5})
    g2 = build_graph_dict(st2, state, cfg=cfg)
    # mixed instance graph
    mixed = mixed_instance()
    st3 = build_static(mixed, cfg, *root_lp(mixed))
    g3 = build_graph_dict(st3, tok_mask=np.array([False, True]), x_visible=np.array([1.0, 2.0, 2.0]), cfg=cfg)
    for g in (g1, g2, g3):
        GraphBatch.from_numpy(g)
    batch = GraphBatch.collate([g1, g2, g3])
    assert batch.n_graphs == 3
    assert batch.N_var == setcover.n + conflict_small.n + mixed.n
    assert batch.N_tok == T1 + conflict_small.tokens().n_tokens + 2
    w = feature_widths(cfg)
    assert (batch.F_var, batch.F_con, batch.F_edge, batch.F_cand, batch.F_global) == (
        w["F_var"], w["F_con"], w["F_edge"], w["F_cand"], w["F_global"])
    model = Denoiser(DenoiserConfig(**w, use_global=cfg.use_global, hidden=32, layers=2, head_hidden=32), init_seed=0)
    logits = model(batch)
    lp = model.log_probs(batch, logits)
    assert logits.shape == (batch.N_cand,) and lp.shape == (batch.N_cand,)
    assert not torch.isnan(logits).any() and not torch.isnan(lp).any()
    assert torch.isfinite(logits[batch.cand_admissible]).all()
    assert torch.isneginf(logits[~batch.cand_admissible]).all()
    # the training graph alone gives a finite weighted NLL
    b1 = GraphBatch.from_numpy(g1)
    nll = Denoiser.masked_nll(model.log_probs(b1), b1)
    assert torch.isfinite(nll) and nll.item() > 0


# ---------------------------------------------------------------------------
# static feature semantics
# ---------------------------------------------------------------------------
def test_row_and_rhs_are_coscaled_and_edge_scales():
    inst = Instance.from_rows("scale", [({0: 3.0, 1: -6.0, 2: 1.5}, "<=", 9.0), ({0: 1.0, 2: 0.5}, ">=", 0.25)],
                              c=[0.0, 0.0, 0.0])
    st = build_static(inst, CFG)
    assert np.allclose(st.row_scale, [6.0, 1.0]) and np.allclose(st.col_scale, [3.0, 6.0, 1.5])
    assert st.obj_scale == 1.0                                              # all-zero objective
    cn = con_feature_names(CFG)
    rhs = st.con_static[:, col(cn, "rhs")]
    assert np.allclose(rhs, inst.b / np.array([6.0, 1.0]))                  # b_j / max|a_j|
    assert np.allclose(rhs, [1.5, 0.25])
    a = inst.A.data
    assert np.allclose(st.edge_feat[:, 0], a / st.row_scale[st.edge_con])
    assert np.allclose(st.edge_feat[:, 1], a / st.col_scale[st.edge_var])
    assert np.allclose(st.edge_feat[:3, 0], [0.5, -1.0, 0.25])
    assert np.allclose(st.edge_feat[:3, 1], [1.0, -1.0, 1.0])
    assert np.array_equal(st.con_static[:, :3], [[1, 0, 0], [0, 0, 1]])   # sense one-hot LE / GE


def test_variable_static_features_mixed():
    inst = mixed_instance()
    st = build_static(inst, CFG)
    names = var_feature_names(CFG)
    v = st.var_static
    assert np.allclose(v[:, col(names, "obj")], np.array([1.0, -2.0, 0.5]) / 2.0)
    assert np.allclose(v[:, col(names, "degree")], np.log1p([2, 3, 2]) / 10.0)
    assert st.bound_scale == 10.0
    assert np.allclose(v[:, col(names, "lb")], 0.0) and np.allclose(v[:, col(names, "ub")], [0.1, 0.5, 1.0])
    assert np.all(v[:, col(names, "lb_inf")] == 0) and np.all(v[:, col(names, "ub_inf")] == 0)
    assert np.array_equal(v[:, col(names, "is_int")], [1, 1, 0])
    assert np.array_equal(v[:, col(names, "is_token")], [1, 1, 0])
    assert np.allclose(v[:, col(names, "dom_size")], np.log1p([2, 3, 0]))
    assert np.array_equal(st.var_lo, [0, 0, 0]) and np.array_equal(st.var_hi, [1, 5, 10])
    # candidate features: token 0 = x0 {0,1}, token 1 = x1 {0,2,5}
    assert np.array_equal(st.tok_kind, [VAR_TOKEN, VAR_TOKEN])
    assert np.array_equal(st.cand_tok, [0, 0, 1, 1, 1]) and np.array_equal(st.cand_var, [0, 0, 1, 1, 1])
    expected = np.array([[0.0, 1, 0, 0.0, 0.0], [1.0, 0, 1, 0.5, 1.0],
                         [0.0, 1, 0, 0.0, 0.0], [0.4, 0, 0, -0.4, 0.5], [1.0, 0, 1, -1.0, 1.0]])
    assert np.allclose(st.cand_feat_static, expected)


def test_infinite_bounds_saturate_with_indicator():
    inst = Instance.from_rows("inf", [({0: 1.0, 1: 1.0}, "<=", 5.0)], c=[1.0, 1.0], lb=[0.0, -np.inf],
                              ub=[1.0, np.inf], is_int=[True, False])
    st = build_static(inst, CFG)
    names = var_feature_names(CFG)
    assert st.bound_scale == 1.0
    assert np.allclose(st.var_static[1, [col(names, "lb"), col(names, "ub")]], [-FEATURE_CLIP, FEATURE_CLIP])
    assert np.allclose(st.var_static[1, [col(names, "lb_inf"), col(names, "ub_inf")]], [1, 1])
    assert np.allclose(st.var_static[0, [col(names, "lb_inf"), col(names, "ub_inf")]], [0, 0])
    g = build_graph_dict(st, PartialState(inst))
    cn = con_feature_names(CFG)
    row = g["con_feat"][0]
    assert row[col(cn, "minact_inf")] == 1 and row[col(cn, "maxact_inf")] == 1
    assert row[col(cn, "slack_min")] == FEATURE_CLIP and row[col(cn, "slack_max")] == FEATURE_CLIP
    assert row[col(cn, "is_satisfied")] == 0
    check_bounded(g)


def test_group_candidates_have_zero_features_and_alternative_vars():
    inst = group_instance()
    st = build_static(inst, CFG)
    assert np.array_equal(st.tok_kind, [GROUP_TOKEN, GROUP_TOKEN])
    assert np.array_equal(st.cand_tok, [0, 0, 0, 1, 1, 1]) and np.array_equal(st.cand_var, np.arange(6))
    assert np.all(st.cand_feat_static == 0)
    names = var_feature_names(CFG)
    assert np.allclose(st.var_static[:, col(names, "dom_size")], np.log1p(2.0))
    assert np.all(st.var_static[:, col(names, "is_token")] == 1)


# ---------------------------------------------------------------------------
# dynamic row features
# ---------------------------------------------------------------------------
def test_dynamic_row_features_follow_the_state():
    inst = tiny_row_instance()                      # 2 x0 + 3 x1 + x2 <= 4, row_scale 3
    st = build_static(inst, CFG)
    cn = con_feature_names(CFG)
    idx = {nm: col(cn, nm) for nm in ("fixed_contrib", "slack_min", "slack_max", "frac_fixed", "is_satisfied",
                                       "minact_inf", "maxact_inf", "rhs")}
    state = PartialState(inst)
    r0 = build_graph_dict(st, state)["con_feat"][0]
    assert np.isclose(r0[idx["rhs"]], 4 / 3)
    assert np.isclose(r0[idx["fixed_contrib"]], 0.0)
    assert np.isclose(r0[idx["slack_min"]], (4 - 0) / 3)                    # minact = 0
    assert np.isclose(r0[idx["slack_max"]], (6 - 4) / 3)                    # maxact = 6
    assert r0[idx["frac_fixed"]] == 0 and r0[idx["is_satisfied"]] == 0
    assert r0[idx["minact_inf"]] == 0 and r0[idx["maxact_inf"]] == 0

    state.fix(1, 1, True, {"decision": 1})                                  # x1 = 1
    r1 = build_graph_dict(st, state)["con_feat"][0]
    assert np.isclose(r1[idx["fixed_contrib"]], 3 / 3)
    assert np.isclose(r1[idx["slack_min"]], (4 - 3) / 3)
    assert np.isclose(r1[idx["slack_max"]], (6 - 4) / 3)
    assert np.isclose(r1[idx["frac_fixed"]], 1 / 3) and r1[idx["is_satisfied"]] == 0

    state.fix(0, 0, True, {"decision": 0})                                  # x0 = 0 -> maxact = 4
    r2 = build_graph_dict(st, state)["con_feat"][0]
    assert np.isclose(r2[idx["fixed_contrib"]], 1.0)
    assert np.isclose(r2[idx["slack_min"]], 1 / 3)
    assert np.isclose(r2[idx["slack_max"]], 0.0)
    assert np.isclose(r2[idx["frac_fixed"]], 2 / 3) and r2[idx["is_satisfied"]] == 1

    # dynamic block absent when switched off. Static block unchanged
    st_off = build_static(inst, FeatureConfig(dynamic_row_features=False))
    g_off = build_graph_dict(st_off, state)
    assert g_off["con_feat"].shape[1] == len(con_feature_names(FeatureConfig(dynamic_row_features=False)))
    assert np.allclose(g_off["con_feat"][0], r2[:g_off["con_feat"].shape[1]])


def test_row_activity_bounds_match_brute_force(setcover):
    st = build_static(setcover, CFG)
    rng = np.random.default_rng(3)
    lb = np.where(rng.random(setcover.n) < 0.3, 1.0, 0.0)
    ub = np.where(rng.random(setcover.n) < 0.3, lb, 1.0)
    lb = np.minimum(lb, ub)
    act = row_activity_bounds(st, lb, ub)
    A = setcover.A.toarray()
    minact = np.where(A > 0, A * lb, A * ub).sum(1)
    maxact = np.where(A > 0, A * ub, A * lb).sum(1)
    fixed = lb == ub
    assert np.allclose(act["minact_fin"], minact) and np.allclose(act["maxact_fin"], maxact)
    assert np.allclose(act["fixed_contrib"], (A * np.where(fixed, lb, 0.0)).sum(1))
    assert np.array_equal(act["n_fixed"], ((A != 0) & fixed[None, :]).sum(1))
    assert not act["min_inf"].any() and not act["max_inf"].any()


# ---------------------------------------------------------------------------
# training path
# ---------------------------------------------------------------------------
def test_training_path_targets_masks_and_visible_values(setcover):
    st = build_static(setcover, CFG, *root_lp(setcover))
    tk = setcover.tokens()
    rng = np.random.default_rng(1)
    x = np.ones(setcover.n)
    x[rng.random(setcover.n) < 0.4] = 0.0                    # any representable 0/1 vector
    mask = rng.random(tk.n_tokens) < 0.5
    lw = np.where(mask, 2.5, 0.0)
    g = build_graph_dict(st, tok_mask=mask, x_visible=x, loss_weight=lw)
    names = var_feature_names(CFG)
    assert np.array_equal(g["target"], tk.encode(x))
    assert np.array_equal(g["tok_masked"], mask)
    assert np.allclose(g["loss_weight"], lw)
    is_masked = g["var_feat"][:, col(names, "is_masked")]
    visible = g["var_feat"][:, col(names, "visible_value")]
    assert np.array_equal(is_masked, mask[tk.var_token])
    assert np.allclose(visible[~mask[tk.var_token]], x[~mask[tk.var_token]])   # (value - 0) / (1 - 0)
    assert np.all(visible[mask[tk.var_token]] == 0)
    assert np.array_equal(g["var_feat"][:, col(names, "is_decision")], (~mask)[tk.var_token])
    # admissibility: masked tokens fully admissible, visible tokens exactly at the clean candidate
    adm = g["cand_admissible"]
    n_adm = np.bincount(st.cand_tok[adm], minlength=tk.n_tokens)
    assert np.all(n_adm[mask] == tk.sizes()[mask]) and np.all(n_adm[~mask] == 1)
    pos = np.arange(st.cand_tok.size) - st.tok_offsets[st.cand_tok]
    assert np.all(adm[(~mask)[st.cand_tok]] == (pos == g["target"][st.cand_tok])[(~mask)[st.cand_tok]])
    adm_frac = g["var_feat"][:, col(names, "adm_frac")]
    assert np.allclose(adm_frac[mask[tk.var_token]], 1.0) and np.allclose(adm_frac[~mask[tk.var_token]], 0.5)
    assert np.isclose(g["global_feat"][0], mask.mean())
    assert np.allclose(g["global_feat"][1:], [np.log1p(setcover.n) / 10, np.log1p(setcover.m) / 10])
    # an explicit target is passed through unchanged
    tgt = np.zeros(tk.n_tokens, dtype=np.int64)
    assert np.array_equal(build_graph_dict(st, tok_mask=mask, x_visible=x, target=tgt)["target"], tgt)
    with pytest.raises(ValueError):
        build_graph_dict(st, tok_mask=mask)                       # x_visible missing


def test_training_path_mixed_visible_scaling_and_no_leak():
    inst = mixed_instance()
    st = build_static(inst, CFG, *root_lp(inst))
    names = var_feature_names(CFG)
    x = np.array([1.0, 2.0, 2.0])
    assert inst.verify(x)[0]
    g = build_graph_dict(st, tok_mask=np.array([True, False]), x_visible=x)
    v = g["var_feat"]
    assert np.array_equal(g["target"], [1, 1])
    assert np.array_equal(v[:, col(names, "is_masked")], [1, 0, 0])            # continuous: never masked
    assert np.isclose(v[1, col(names, "visible_value")], (2 - 0) / (5 - 0))    # gapped domain hull [0, 5]
    assert v[0, col(names, "visible_value")] == 0 and v[2, col(names, "visible_value")] == 0
    assert np.array_equal(v[:, col(names, "is_token")], [1, 1, 0])
    assert np.array_equal(g["cand_admissible"], [True, True, False, True, False])
    # the masked token's clean value and the continuous values never influence the features
    x_other = np.array([0.0, 2.0, 7.0])
    g_other = build_graph_dict(st, tok_mask=np.array([True, False]), x_visible=x_other)
    for k in ("var_feat", "con_feat", "cand_admissible", "tok_masked", "global_feat"):
        assert np.array_equal(g[k], g_other[k]), k
    assert np.array_equal(g_other["target"], [0, 1])
    # visible gapped token: working bounds are the fixed value -> row 2 (2 x1 - x2 == 2, scale 2) has
    # fixed contribution 4 / 2 and minact = 4 - 10, maxact = 4 - 0
    cn = con_feature_names(CFG)
    r2 = g["con_feat"][2]
    assert np.isclose(r2[col(cn, "fixed_contrib")], 2.0)
    assert np.isclose(r2[col(cn, "slack_min")], (2 - (4 - 10)) / 2)
    assert np.isclose(r2[col(cn, "slack_max")], ((4 - 0) - 2) / 2)
    check_bounded(g)
    GraphBatch.from_numpy(g)


def test_encode_solution_matches_tokenspec(setcover, conflict_small):
    for inst, x in ((setcover, (np.arange(setcover.n) % 3 == 0).astype(float)),
                    (conflict_small, conflict_solution(conflict_small)),
                    (mixed_instance(), np.array([0.0, 5.0, 8.0]))):
        st = build_static(inst, CFG)
        assert np.array_equal(encode_solution(st, x), inst.tokens().encode(x))
    st = build_static(mixed_instance(), CFG)
    with pytest.raises(ValueError):
        encode_solution(st, np.array([0.0, 3.0, 0.0]))                     # 3 not in {0, 2, 5}
    stg = build_static(group_instance(), CFG)
    with pytest.raises(ValueError):
        encode_solution(stg, np.array([1, 1, 0, 0, 1, 0.0]))               # two alternatives selected


@pytest.mark.parametrize("propagate", [False, True])
def test_training_path_conflict_instance_with_and_without_propagation(conflict_small, propagate):
    cfg = FeatureConfig(propagate_training_states=propagate)
    st = build_static(conflict_small, cfg)
    x = conflict_solution(conflict_small)
    tk = conflict_small.tokens()
    mask = np.arange(tk.n_tokens) % 2 == 0
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        g = build_graph_dict(st, tok_mask=mask, x_visible=x, cfg=cfg)
    names = var_feature_names(cfg)
    assert np.array_equal(g["target"], tk.encode(x))
    assert np.array_equal(g["tok_masked"], mask)
    vis = g["var_feat"][:, col(names, "visible_value")]
    tok_of = tk.var_token
    assert np.allclose(vis[~mask[tok_of]], x[~mask[tok_of]])                # 0/1 value of the alternative
    assert np.all(vis[mask[tok_of]] == 0)
    # the clean candidate of every token stays admissible (sound propagation never removes it)
    flat = st.tok_offsets[:-1] + g["target"]
    assert g["cand_admissible"][flat].all()
    n_adm = np.bincount(st.cand_tok[g["cand_admissible"]], minlength=tk.n_tokens)
    assert np.all(n_adm[~mask] == 1)
    if not propagate:
        assert np.all(n_adm[mask] == tk.sizes()[mask])
    GraphBatch.from_numpy(g)
    check_bounded(g)


# ---------------------------------------------------------------------------
# inference path
# ---------------------------------------------------------------------------
def test_inference_path_from_partial_state_groups():
    inst = group_instance()
    st = build_static(inst, CFG)
    names, cn = var_feature_names(CFG), con_feature_names(CFG)
    state = PartialState(inst)
    state.fix(0, 2, True, {"decision": 0})                       # y2 = 1 -> y0 = y1 = 0
    state.remove(1, 1, {"row": 2})                               # y4 removed from the masked group token
    g = build_graph_dict(st, state)
    assert np.array_equal(g["tok_masked"], [False, True])
    assert np.array_equal(g["cand_admissible"], [False, False, True, True, False, True])
    v = g["var_feat"]
    assert np.array_equal(v[:, col(names, "is_masked")], [0, 0, 0, 1, 1, 1])
    assert np.array_equal(v[:, col(names, "visible_value")], [0, 0, 1, 0, 0, 0])
    assert np.array_equal(v[:, col(names, "is_decision")], [1, 1, 1, 0, 0, 0])
    assert np.allclose(v[:, col(names, "adm_frac")], [1 / 3] * 3 + [2 / 3] * 3)
    assert np.isclose(g["global_feat"][0], state.mask_fraction()) and g["global_feat"][0] == 0.5
    r = g["con_feat"]
    assert np.isclose(r[0, col(cn, "fixed_contrib")], 1.0) and r[0, col(cn, "is_satisfied")] == 1
    assert np.isclose(r[0, col(cn, "frac_fixed")], 1.0)
    assert np.isclose(r[1, col(cn, "fixed_contrib")], 0.0) and np.isclose(r[1, col(cn, "frac_fixed")], 1 / 3)
    assert np.isclose(r[1, col(cn, "slack_min")], 1.0) and np.isclose(r[1, col(cn, "slack_max")], 1.0)
    assert np.isclose(r[2, col(cn, "fixed_contrib")], 0.0) and np.isclose(r[2, col(cn, "slack_max")], 0.0)
    assert r[2, col(cn, "is_satisfied")] == 1                    # y0 = 0 fixed: y0 + y3 <= 1 always holds
    # rollback restores the fresh-state features exactly
    mark = state.snapshot()
    state.fix(1, 0, True, {"decision": 1})
    g_fixed = build_graph_dict(st, state)
    assert g_fixed["tok_masked"].sum() == 0 and g_fixed["global_feat"][0] == 0
    state.rollback(mark)
    assert_graph_equal(build_graph_dict(st, state), g)
    # a state of another instance is rejected
    with pytest.raises(ValueError):
        build_graph_dict(st, PartialState(mixed_instance()))


def test_inference_path_conflict_small(conflict_small):
    st = build_static(conflict_small, CFG, *root_lp(conflict_small))
    state = PartialState(conflict_small)
    for t in range(0, 30, 3):
        state.fix(t, t % conflict_small.tokens().n_cands(t), True, {"decision": t})
    g = build_graph_dict(st, state)
    tk = conflict_small.tokens()
    assert np.array_equal(g["tok_masked"], state.fixed < 0)
    x, _ = state.partial_vector()
    names = var_feature_names(CFG)
    vis = g["var_feat"][:, col(names, "visible_value")]
    fixed_vars = np.flatnonzero(~(state.fixed < 0)[tk.var_token])
    assert np.array_equal(vis[fixed_vars], x[fixed_vars])
    adm = np.concatenate([state.admissible(t) for t in range(tk.n_tokens)])
    assert np.array_equal(g["cand_admissible"], adm)
    assert np.array_equal(g["var_feat"][:, col(names, "is_decision")], state.decision[tk.var_token])
    check_bounded(g)
    GraphBatch.from_numpy(g)


# ---------------------------------------------------------------------------
# root LP
# ---------------------------------------------------------------------------
def test_root_lp_sign_convention_hand_lp():
    # min -x0 - 3 x1 + x2  s.t.  x0 + x1 <= 1 (LE), x0 + x2 >= 0.5 (GE), 0 <= x <= (1, 2, 1)
    inst = Instance.from_rows("lp", [({0: 1.0, 1: 1.0}, "<=", 1.0), ({0: 1.0, 2: 1.0}, ">=", 0.5)],
                              c=[-1.0, -3.0, 1.0], ub=[1.0, 2.0, 1.0], is_int=[True, True, True])
    out = root_lp(inst)
    assert out is not None
    x, y, d = out
    assert np.allclose(x, [0.0, 1.0, 0.5], atol=1e-7)
    assert np.allclose(y, [-3.0, 1.0], atol=1e-7)                 # d obj / d b: LE <= 0, GE >= 0
    assert np.allclose(d, [1.0, 0.0, 0.0], atol=1e-7)             # c - A^T y. X0 nonbasic at lb: d >= 0
    assert np.allclose(d, inst.c - inst.A.T @ y)
    # EQ rows: min x0 + x1 s.t. x0 + x1 == 1 -> y = 1
    eq = Instance.from_rows("eq", [({0: 1.0, 1: 1.0}, "==", 1.0)], c=[1.0, 1.0])
    x, y, d = root_lp(eq)
    assert np.isclose(x.sum(), 1.0) and np.isclose(y[0], 1.0) and np.allclose(d, 0.0, atol=1e-9)
    # GE rows: min x0 + x1 s.t. x0 + x1 >= 1 -> y = +1 (the row is negated internally, sign mapped back)
    ge = Instance.from_rows("ge", [({0: 1.0, 1: 1.0}, ">=", 1.0)], c=[1.0, 1.0])
    x, y, d = root_lp(ge)
    assert np.isclose(y[0], 1.0) and np.allclose(d, 0.0, atol=1e-9)
    # infeasible LP -> None
    bad = Instance.from_rows("bad", [({0: 1.0, 1: 1.0}, ">=", 3.0)], c=[1.0, 1.0])
    assert root_lp(bad) is None


def test_root_lp_kkt_on_setcover(setcover, conflict_small):
    for inst in (setcover, conflict_small, mixed_instance()):
        out = root_lp(inst)
        assert out is not None
        x, y, d = out
        tol = 1e-6
        assert np.all(x >= inst.lb - tol) and np.all(x <= inst.ub + tol)
        assert np.all(inst.violation(x) <= tol)
        assert np.all(y[inst.sense == LE] <= tol) and np.all(y[inst.sense == GE] >= -tol)
        assert np.allclose(d, inst.c - inst.A.T @ y)
        at_lb = np.abs(x - inst.lb) <= tol
        at_ub = np.abs(x - inst.ub) <= tol
        assert np.all(d[at_lb & ~at_ub] >= -tol)                  # nonbasic at lb: reduced cost >= 0
        assert np.all(d[at_ub & ~at_lb] <= tol)                   # nonbasic at ub: reduced cost <= 0
        assert np.all(np.abs(d[~at_lb & ~at_ub]) <= tol)          # basic: 0
        # complementary slackness on rows and strong duality
        slack = inst.b - inst.activity(x)
        assert np.all(np.abs(y) * np.abs(slack) <= 1e-5)
        dual_obj = inst.b @ y + inst.lb @ np.maximum(d, 0) - inst.ub @ np.maximum(-d, 0)
        assert np.isclose(inst.objective(x), dual_obj, atol=1e-6, rtol=1e-9)


def test_lp_features_from_root_lp_mixed():
    inst = mixed_instance()
    x, y, d = root_lp(inst)
    st = build_static(inst, CFG, x, y, d)
    names, cn = var_feature_names(CFG), con_feature_names(CFG)
    assert st.has_lp
    assert np.allclose(st.var_static[:, col(names, "lp_value")], x / st.bound_scale)
    frac = np.where(inst.is_int, np.abs(x - np.round(x)), 0.0)
    assert np.allclose(st.var_static[:, col(names, "lp_frac")], frac)
    assert np.allclose(st.var_static[:, col(names, "lp_reduced")], np.clip(d / st.obj_scale, -10, 10))
    assert np.allclose(st.con_static[:, col(cn, "lp_dual")], np.clip(y * st.row_scale / st.obj_scale, -10, 10))
    assert np.allclose(st.con_static[:, col(cn, "lp_slack")], (inst.b - inst.A @ x) / st.row_scale, atol=1e-9)
    # missing reduced costs are recomputed from the duals
    st2 = build_static(inst, CFG, x, y, None)
    assert np.allclose(st2.var_static, st.var_static, atol=1e-6)


# ---------------------------------------------------------------------------
# determinism and misc
# ---------------------------------------------------------------------------
def test_determinism(setcover, conflict_small):
    for inst in (setcover, conflict_small, mixed_instance()):
        lp1, lp2 = root_lp(inst), root_lp(inst)
        for a, b in zip(lp1, lp2):
            assert np.array_equal(a, b)
        s1, s2 = build_static(inst, CFG, *lp1), build_static(inst, CFG, *lp2)
        for name in ("var_static", "con_static", "edge_feat", "cand_feat_static", "row_scale", "col_scale"):
            assert np.array_equal(getattr(s1, name), getattr(s2, name)), name
        state = PartialState(inst)
        state.fix(0, 0, True, {"decision": 0})
        assert_graph_equal(build_graph_dict(s1, state), build_graph_dict(s2, state))
        tk = inst.tokens()
        x = conflict_solution(inst) if inst.groups else np.ones(inst.n) * (inst.ub if inst.ub.max() <= 1 else 0.0)
        if inst.name == "mixed":
            x = np.array([1.0, 2.0, 2.0])
        mask = np.arange(tk.n_tokens) % 3 == 0
        assert_graph_equal(build_graph_dict(s1, tok_mask=mask, x_visible=x), build_graph_dict(s2, tok_mask=mask, x_visible=x))


def test_token_free_instance_builds_a_dict():
    inst = Instance.from_rows("cont", [({0: 1.0, 1: 1.0}, "<=", 3.0)], c=[1.0, 1.0], ub=[2.0, 2.0],
                              is_int=[False, False])
    st = build_static(inst, CFG)
    assert st.n_tokens == 0 and st.cand_tok.shape == (0,) and st.cand_feat_static.shape == (0, st.F_cand)
    g = build_graph_dict(st, PartialState(inst))
    assert g["tok_masked"].shape == (0,) and g["cand_admissible"].shape == (0,)
    assert g["global_feat"][0] == 0.0
    names = var_feature_names(CFG)
    assert np.all(g["var_feat"][:, col(names, "is_token")] == 0)
    check_bounded(g)
