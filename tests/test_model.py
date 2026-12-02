"""Tests for cgmde.model: GraphBatch, segment ops, BipartiteEncoder, Denoiser.

All tests are deterministic (torch.manual_seed / explicit numpy Generators) and
run on CPU on tiny hand-built graphs.
"""
from __future__ import annotations

import math

import numpy as np
import pytest
import torch

from cgmde.model.batch import (GROUP_TOKEN, VAR_TOKEN, GraphBatch, segment_logsumexp, segment_max,
                              segment_sum)
from cgmde.model.gnn import BipartiteEncoder
from cgmde.model.denoiser import Denoiser, DenoiserConfig

F_VAR, F_CON, F_EDGE, F_CAND, F_GLOBAL = 4, 3, 2, 5, 1


# ---------------------------------------------------------------------------
# synthetic graphs
# ---------------------------------------------------------------------------
def graph_a(masked: tuple[bool, bool] = (True, True), admissible: np.ndarray | None = None,
            with_global: bool = False, seed: int = 0) -> dict:
    """3 variables, 2 rows.  Token 0 = VAR token of variable 0 with domain {0, 2, 5}.
    Token 1 = GROUP token over variables {1, 2}.  Row 0: x0 + x1 <= 5, row 1: x1 + x2 == 1."""
    rng = np.random.default_rng(seed)
    dom = np.array([0.0, 2.0, 5.0])
    c0 = 1.5
    cand_feat = np.zeros((5, F_CAND), np.float32)
    cand_feat[:3, 0] = dom / 5.0
    cand_feat[:3, 1] = dom == dom.min()
    cand_feat[:3, 2] = dom == dom.max()
    cand_feat[:3, 3] = c0 * dom / 5.0
    cand_feat[:3, 4] = np.arange(3) / 2.0
    g = {
        "var_feat": rng.normal(size=(3, F_VAR)).astype(np.float32),
        "con_feat": rng.normal(size=(2, F_CON)).astype(np.float32),
        "edge_var": np.array([0, 1, 1, 2]),
        "edge_con": np.array([0, 0, 1, 1]),
        "edge_feat": rng.normal(size=(4, F_EDGE)).astype(np.float32),
        "tok_kind": np.array([VAR_TOKEN, GROUP_TOKEN], np.int8),
        "tok_masked": np.array(masked, bool),
        "cand_tok": np.array([0, 0, 0, 1, 1]),
        "cand_var": np.array([0, 0, 0, 1, 2]),
        "cand_feat": cand_feat,
        "cand_admissible": np.ones(5, bool) if admissible is None else np.asarray(admissible, bool),
        "target": np.array([1, 0]),
        "loss_weight": np.array([1.0, 1.0], np.float32),
    }
    if with_global:
        g["global_feat"] = np.array([0.5], np.float32)
    return g


def graph_b(with_global: bool = False, seed: int = 1) -> dict:
    """4 variables, 3 rows, one isolated row (row 2 has no edges) and an isolated variable (3).
    Token 0 = VAR token of variable 0 with domain {0, 1}. Token 1 = GROUP token over {1, 2, 3}.
    Token 2 = VAR token of variable 3 with domain {-1, 0, 1, 4}."""
    rng = np.random.default_rng(seed)
    cand_feat = rng.normal(size=(9, F_CAND)).astype(np.float32)
    cand_feat[2:5] = 0.0                                          # GROUP token: zeros by contract
    g = {
        "var_feat": rng.normal(size=(4, F_VAR)).astype(np.float32),
        "con_feat": rng.normal(size=(3, F_CON)).astype(np.float32),
        "edge_var": np.array([0, 1, 2, 1, 2]),
        "edge_con": np.array([0, 0, 0, 1, 1]),
        "edge_feat": rng.normal(size=(5, F_EDGE)).astype(np.float32),
        "tok_kind": np.array([VAR_TOKEN, GROUP_TOKEN, VAR_TOKEN], np.int8),
        "tok_masked": np.array([True, False, True]),
        "cand_tok": np.array([0, 0, 1, 1, 1, 2, 2, 2, 2]),
        "cand_var": np.array([0, 0, 1, 2, 3, 3, 3, 3, 3]),
        "cand_feat": cand_feat,
        "cand_admissible": np.array([True, True, True, False, True, True, True, True, True]),
        "target": np.array([0, 2, 3]),
        "loss_weight": np.array([0.5, 0.0, 2.0], np.float32),
    }
    if with_global:
        g["global_feat"] = np.array([0.25], np.float32)
    return g


def default_cfg(**kw) -> DenoiserConfig:
    base = dict(F_var=F_VAR, F_con=F_CON, F_edge=F_EDGE, F_cand=F_CAND, F_global=F_GLOBAL)
    base.update(kw)
    return DenoiserConfig(**base)


def small_cfg(**kw) -> DenoiserConfig:
    return default_cfg(hidden=32, layers=2, head_hidden=32, **kw)


def token_prob_sums(lp: torch.Tensor, batch: GraphBatch) -> torch.Tensor:
    p = torch.where(torch.isfinite(lp), torch.exp(lp), torch.zeros_like(lp))
    return segment_sum(p, batch.cand_tok, batch.N_tok)


# ---------------------------------------------------------------------------
# GraphBatch
# ---------------------------------------------------------------------------
def test_from_numpy_shapes_widths_and_defaults():
    b = GraphBatch.from_numpy(graph_a())
    assert (b.F_var, b.F_con, b.F_edge, b.F_cand, b.F_global) == (F_VAR, F_CON, F_EDGE, F_CAND, 0)
    assert (b.N_var, b.N_con, b.E, b.N_tok, b.N_cand, b.n_graphs) == (3, 2, 4, 2, 5, 1)
    assert b.var_feat.dtype == torch.float32 and b.edge_var.dtype == torch.long
    assert b.tok_kind.dtype == torch.int8 and b.tok_masked.dtype == torch.bool
    assert b.cand_admissible.dtype == torch.bool and b.loss_weight.dtype == torch.float32
    assert b.var_batch.tolist() == [0, 0, 0] and b.con_batch.tolist() == [0, 0] and b.tok_batch.tolist() == [0, 0]
    assert b.token_counts().tolist() == [3, 2] and b.token_offsets().tolist() == [0, 3]
    g = graph_a()
    del g["target"], g["loss_weight"]
    b2 = GraphBatch.from_numpy(g)
    assert b2.target.tolist() == [-1, -1] and b2.loss_weight.tolist() == [0.0, 0.0]
    b3 = GraphBatch.from_numpy(graph_a(with_global=True))
    assert b3.global_feat.shape == (1, F_GLOBAL)


def test_collate_offsets_two_graphs():
    b = GraphBatch.collate([graph_a(), graph_b()])
    assert b.n_graphs == 2 and (b.N_var, b.N_con, b.E, b.N_tok, b.N_cand) == (7, 5, 9, 5, 14)
    assert b.var_batch.tolist() == [0, 0, 0, 1, 1, 1, 1]
    assert b.con_batch.tolist() == [0, 0, 1, 1, 1]
    assert b.tok_batch.tolist() == [0, 0, 1, 1, 1]
    assert b.edge_var.tolist() == [0, 1, 1, 2, 3, 4, 5, 4, 5]
    assert b.edge_con.tolist() == [0, 0, 1, 1, 2, 2, 2, 3, 3]
    assert b.cand_tok.tolist() == [0, 0, 0, 1, 1, 2, 2, 3, 3, 3, 4, 4, 4, 4]
    assert b.cand_var.tolist() == [0, 0, 0, 1, 2, 3, 3, 4, 5, 6, 6, 6, 6, 6]
    assert b.token_counts().tolist() == [3, 2, 2, 3, 4] and b.token_offsets().tolist() == [0, 3, 5, 7, 10]
    assert b.target.tolist() == [1, 0, 0, 2, 3]
    assert b.global_feat.shape == (2, 0)
    bg = GraphBatch.collate([graph_a(with_global=True), graph_b(with_global=True)])
    assert bg.global_feat.shape == (2, F_GLOBAL) and bg.global_feat[:, 0].tolist() == [0.5, 0.25]
    with pytest.raises(ValueError):
        GraphBatch.collate([graph_a(with_global=True), graph_b()])
    with pytest.raises(ValueError):
        g = graph_a()
        g["cand_tok"] = np.array([0, 1, 0, 1, 1])              # not contiguous
        GraphBatch.from_numpy(g)
    with pytest.raises(ValueError):
        g = graph_a()
        g["target"] = np.array([3, 0])                         # position >= n_candidates
        GraphBatch.from_numpy(g)
    same = b.to("cpu")
    assert same is b


# ---------------------------------------------------------------------------
# segment ops
# ---------------------------------------------------------------------------
def test_segment_ops_match_torch_and_handle_inf():
    torch.manual_seed(0)
    seg = torch.tensor([0, 0, 0, 1, 1, 3, 3, 3, 3])               # segment 2 is empty
    vals = torch.randn(9, requires_grad=True)
    v = vals.detach().clone()
    v[3:5] = float("-inf")                                        # segment 1 all -inf
    v[5] = float("-inf")                                          # one -inf in segment 3
    v.requires_grad_(True)
    lse = segment_logsumexp(v, seg, 4)
    assert torch.isclose(lse[0], torch.logsumexp(v[:3], 0))
    assert lse[1] == float("-inf") and lse[2] == float("-inf")
    assert torch.isclose(lse[3], torch.logsumexp(v[6:9], 0))
    assert not torch.isnan(lse).any()
    lse[torch.isfinite(lse)].sum().backward()
    assert torch.isfinite(v.grad).all()
    assert torch.allclose(v.grad[:3], torch.softmax(v[:3].detach(), 0))
    assert v.grad[3:6].abs().sum() == 0.0
    mx = segment_max(v.detach(), seg, 4)
    assert mx[0] == v[:3].max() and mx[1] == float("-inf") and mx[2] == float("-inf") and mx[3] == v[6:9].max()
    s = segment_sum(torch.ones(9), seg, 4)
    assert s.tolist() == [3.0, 2.0, 0.0, 4.0]
    # large values: no overflow
    big = torch.tensor([1000.0, 1000.0, -1e30])
    assert torch.isclose(segment_logsumexp(big, torch.zeros(3, dtype=torch.long), 1)[0],
                         torch.tensor(1000.0 + math.log(2.0)))


# ---------------------------------------------------------------------------
# encoder
# ---------------------------------------------------------------------------
def test_encoder_shapes_isolated_nodes_and_no_edges():
    torch.manual_seed(0)
    b = GraphBatch.collate([graph_a(), graph_b()])                  # graph_b has an isolated row and variable
    enc = BipartiteEncoder(F_VAR, F_CON, F_EDGE, hidden=32, layers=2)
    hv, hc = enc(b.var_feat, b.con_feat, b.edge_var, b.edge_con, b.edge_feat)
    assert hv.shape == (7, 32) and hc.shape == (5, 32)
    assert torch.isfinite(hv).all() and torch.isfinite(hc).all()
    hv0, hc0 = enc(b.var_feat, b.con_feat, b.edge_var[:0], b.edge_con[:0], b.edge_feat[:0])
    assert torch.isfinite(hv0).all() and torch.isfinite(hc0).all()
    with pytest.raises(ValueError):
        enc(b.var_feat[:, :2], b.con_feat, b.edge_var, b.edge_con, b.edge_feat)
    with pytest.raises(ValueError):
        BipartiteEncoder(F_VAR, F_CON, F_EDGE, use_global=True, F_global=0)


def test_encoder_global_broadcast_changes_output_only_when_enabled():
    torch.manual_seed(0)
    b1 = GraphBatch.from_numpy(graph_a(with_global=True))
    g2 = graph_a(with_global=True)
    g2["global_feat"] = np.array([-3.0], np.float32)
    b2 = GraphBatch.from_numpy(g2)
    m_off = Denoiser(small_cfg(use_global=False), init_seed=1).eval()
    m_on = Denoiser(small_cfg(use_global=True), init_seed=1).eval()
    with torch.no_grad():
        assert torch.equal(m_off(b1), m_off(b2))
        assert not torch.allclose(m_on(b1), m_on(b2))


# ---------------------------------------------------------------------------
# denoiser: probabilities
# ---------------------------------------------------------------------------
def test_forward_and_log_probs_normalise_per_token():
    torch.manual_seed(0)
    b = GraphBatch.collate([graph_a(), graph_b()])
    model = Denoiser(small_cfg(), init_seed=0).eval()
    logits = model(b)
    assert logits.shape == (b.N_cand,) and logits.dtype == torch.float32
    assert torch.isfinite(logits[b.cand_admissible]).all()
    assert logits[~b.cand_admissible].tolist() == [float("-inf")]
    lp = model.log_probs(b)
    assert lp.shape == (b.N_cand,) and lp.dtype == torch.float32
    assert torch.allclose(token_prob_sums(lp, b), torch.ones(b.N_tok), atol=1e-6)
    assert torch.equal(lp, model.log_probs(b, logits))
    # inadmissible candidate: probability exactly 0
    assert torch.exp(lp[~b.cand_admissible]).tolist() == [0.0]
    # compare with a reference per-token softmax
    for t in range(b.N_tok):
        sel = b.cand_tok == t
        ref = torch.log_softmax(logits[sel], 0)
        assert torch.allclose(lp[sel], ref, atol=1e-6)


def test_inadmissible_no_nan_forward_backward():
    torch.manual_seed(0)
    adm = np.array([True, True, False, True, False])              # one dead candidate per token. Targets (1, 0) stay admissible
    b = GraphBatch.from_numpy(graph_a(admissible=adm))
    model = Denoiser(small_cfg(), init_seed=0)
    lp = model.log_probs(b)
    assert not torch.isnan(lp).any()
    assert torch.exp(lp)[~b.cand_admissible].tolist() == [0.0, 0.0]
    assert torch.allclose(token_prob_sums(lp, b), torch.ones(2), atol=1e-6)
    loss = Denoiser.masked_nll(lp, b)
    assert torch.isfinite(loss)
    loss.backward()
    for name, p in model.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), name


def test_all_inadmissible_token_gives_minus_inf():
    torch.manual_seed(0)
    adm = np.array([True, True, True, False, False])              # GROUP token fully dead
    g = graph_a(masked=(True, False), admissible=adm)
    b = GraphBatch.from_numpy(g)
    model = Denoiser(small_cfg(), init_seed=0)
    lp = model.log_probs(b)
    assert not torch.isnan(lp).any()
    assert lp[3:].tolist() == [float("-inf"), float("-inf")]
    assert torch.allclose(token_prob_sums(lp, b)[:1], torch.ones(1), atol=1e-6)
    loss = Denoiser.masked_nll(lp, b)                           # only token 0 is masked
    loss.backward()
    assert torch.isfinite(loss) and all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
    # a masked token whose target is inadmissible is a data bug and raises
    b_bad = GraphBatch.from_numpy(graph_a(masked=(True, True), admissible=adm))
    with pytest.raises(ValueError):
        Denoiser.masked_nll(model.log_probs(b_bad), b_bad)


# ---------------------------------------------------------------------------
# denoiser: loss and training
# ---------------------------------------------------------------------------
def test_masked_nll_formula_and_empty_mask():
    b = GraphBatch.collate([graph_a(), graph_b()])
    torch.manual_seed(0)
    lp_raw = torch.randn(b.N_cand)
    lp = lp_raw - segment_logsumexp(lp_raw, b.cand_tok, b.N_tok)[b.cand_tok]
    loss = Denoiser.masked_nll(lp, b)
    off = b.token_offsets()
    expected = 0.0
    for t in range(b.N_tok):
        if b.tok_masked[t]:
            expected += float(b.loss_weight[t]) * float(-lp[off[t] + b.target[t]])
    assert torch.isclose(loss, torch.tensor(expected / 2.0), atol=1e-6)
    g = graph_a(masked=(False, False))
    assert Denoiser.masked_nll(lp[:5], GraphBatch.from_numpy(g)).item() == 0.0


def test_gradients_flow_and_loss_decreases():
    torch.manual_seed(0)
    b = GraphBatch.collate([graph_a(), graph_b()])
    model = Denoiser(small_cfg(), init_seed=0)
    opt = torch.optim.Adam(model.parameters(), lr=1e-2)
    losses = []
    for _ in range(30):
        opt.zero_grad()
        loss = Denoiser.masked_nll(model.log_probs(b), b)
        loss.backward()
        for name, p in model.named_parameters():
            assert p.grad is not None, name
            assert torch.isfinite(p.grad).all(), name
        opt.step()
        losses.append(loss.item())
    assert all(math.isfinite(v) for v in losses)
    assert losses[-1] < losses[0]


def test_default_config_parameter_count():
    torch.manual_seed(0)
    model = Denoiser(default_cfg())
    n = model.n_params()
    print(f"\nDenoiser default config parameters: {n}")
    assert 500_000 <= n <= 1_500_000
    assert n == sum(p.numel() for p in model.parameters())


# ---------------------------------------------------------------------------
# equivariance
# ---------------------------------------------------------------------------
def test_group_alternative_permutation_equivariance():
    torch.manual_seed(0)
    g = graph_b()
    b = GraphBatch.from_numpy(g)
    model = Denoiser(small_cfg(), init_seed=0).eval()
    with torch.no_grad():
        lp = model.log_probs(b)
    # permute the three alternatives of the GROUP token (flat candidates 2, 3, 4)
    perm = np.array([2, 0, 1])                                    # new position j holds old position perm[j]
    g2 = dict(g)
    for key in ("cand_var", "cand_feat", "cand_admissible"):
        arr = np.array(g[key])
        arr[2:5] = arr[2:5][perm]
        g2[key] = arr
    b2 = GraphBatch.from_numpy(g2)
    with torch.no_grad():
        lp2 = model.log_probs(b2)
    assert torch.allclose(lp2[2:5], lp[2:5][torch.as_tensor(perm)], atol=1e-5, equal_nan=False)
    assert torch.allclose(lp2[:2], lp[:2], atol=1e-5) and torch.allclose(lp2[5:], lp[5:], atol=1e-5)


def test_variable_permutation_equivariance():
    torch.manual_seed(0)
    g = graph_b()
    n_var = g["var_feat"].shape[0]
    rng = np.random.default_rng(3)
    perm = rng.permutation(n_var)                                  # new index j holds old variable perm[j]
    inv = np.argsort(perm)                                         # old variable i -> new index inv[i]
    g2 = dict(g)
    g2["var_feat"] = g["var_feat"][perm]
    g2["edge_var"] = inv[g["edge_var"]]
    g2["cand_var"] = inv[g["cand_var"]]
    b, b2 = GraphBatch.from_numpy(g), GraphBatch.from_numpy(g2)
    model = Denoiser(small_cfg(), init_seed=0).eval()
    with torch.no_grad():
        hv, hc = model.encode(b)
        hv2, hc2 = model.encode(b2)
        lp, lp2 = model.log_probs(b), model.log_probs(b2)
    assert torch.allclose(hv2, hv[torch.as_tensor(perm)], atol=1e-5)
    assert torch.allclose(hc2, hc, atol=1e-5)
    assert torch.allclose(lp2, lp, atol=1e-5)                    # candidate order unchanged


# ---------------------------------------------------------------------------
# config / persistence
# ---------------------------------------------------------------------------
def test_config_roundtrip_and_validation():
    cfg = default_cfg(dropout=0.1, use_global=True)
    d = cfg.to_dict()
    assert DenoiserConfig.from_dict(d) == cfg
    with pytest.raises(ValueError):
        DenoiserConfig.from_dict({**d, "bogus": 1})
    with pytest.raises(ValueError):
        default_cfg(use_global=True, F_global=0)
    with pytest.raises(ValueError):
        default_cfg(dropout=1.0)
    with pytest.raises(ValueError):
        default_cfg(layers=0)


def test_save_load_roundtrip(tmp_path):
    torch.manual_seed(0)
    b = GraphBatch.collate([graph_a(with_global=True), graph_b(with_global=True)])
    model = Denoiser(small_cfg(use_global=True), init_seed=7).eval()
    with torch.no_grad():
        logits = model(b)
    path = tmp_path / "denoiser.pt"
    model.save(path)
    loaded = Denoiser.load(path)
    assert loaded.cfg == model.cfg and not loaded.training
    with torch.no_grad():
        logits2 = loaded(b)
    assert torch.equal(logits, logits2)
    with pytest.raises(ValueError):
        torch.save({"foo": 1}, tmp_path / "bad.pt")
        Denoiser.load(tmp_path / "bad.pt")
