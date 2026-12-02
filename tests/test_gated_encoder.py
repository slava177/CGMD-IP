"""Tests for the edge-gated encoder (``DenoiserConfig.encoder = "gated"``). What they pin:

* the module equals its written definition (a slow per-nonzero reference in float64), untied and tied, with and
  without the global feature, on graphs with isolated nodes and on a graph without edges.
* The denoiser's candidate-head contract and its -inf / NaN guarantees hold with the gated encoder, also at
  extreme inputs and degrees.
* Permutation equivariance (variables, rows, nonzeros) and batch independence.
* Weight tying (cyclic weight sets, a parameter count independent of depth) and gradient checkpointing (the same
  loss and gradients. Used only in training with gradients).
* The closed form of the parameter count.
* The configuration fields: hash-neutral at their defaults,
  validated, and the stored dicts of the encoders.
* A tiny CPU training run through `cgmde.train.train.train` learns and round-trips its checkpoint.
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from cgmde.config import ENCODERS, ExperimentConfig, apply_overrides, reference_config
from cgmde.model import gnn
from cgmde.model.batch import GROUP_TOKEN, VAR_TOKEN, GraphBatch, segment_sum
from cgmde.model.denoiser import ENCODER_BUILDERS, Denoiser, DenoiserConfig
from cgmde.model.gnn import BipartiteEncoder, GatedBipartiteEncoder, gated_encoder_params

REPO = Path(__file__).resolve().parents[1]
RECIPE_A = REPO / "tests" / "recipeA.yaml"
CPU = torch.device("cpu")

F_VAR, F_CON, F_EDGE, F_CAND, F_GLOBAL = 4, 3, 2, 5, 1
#: The feature widths of the default FeatureConfig: every parameter count below uses them.
REAL_WIDTHS = dict(F_var=19, F_con=15, F_edge=2, F_cand=5, F_global=3)


@pytest.fixture(scope="module", autouse=True)
def _one_thread():
    """Tiny graphs: torch's per-op thread dispatch would cost more than the arithmetic (as tests/test_train.py)."""
    n = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(n)


# ---------------------------------------------------------------------------
# synthetic graphs (the layouts of tests/test_model.py)
# ---------------------------------------------------------------------------
def graph_a(masked=(True, True), admissible=None, with_global=False, seed=0) -> dict:
    """3 variables, 2 rows. Token 0 = VAR token of variable 0 with domain {0, 2, 5}. Token 1 = GROUP token over {1, 2}."""
    rng = np.random.default_rng(seed)
    dom = np.array([0.0, 2.0, 5.0])
    cand_feat = np.zeros((5, F_CAND), np.float32)
    cand_feat[:3, 0] = dom / 5.0
    cand_feat[:3, 1] = dom == dom.min()
    cand_feat[:3, 2] = dom == dom.max()
    cand_feat[:3, 3] = 1.5 * dom / 5.0
    cand_feat[:3, 4] = np.arange(3) / 2.0
    g = {"var_feat": rng.normal(size=(3, F_VAR)).astype(np.float32),
         "con_feat": rng.normal(size=(2, F_CON)).astype(np.float32),
         "edge_var": np.array([0, 1, 1, 2]), "edge_con": np.array([0, 0, 1, 1]),
         "edge_feat": rng.normal(size=(4, F_EDGE)).astype(np.float32),
         "tok_kind": np.array([VAR_TOKEN, GROUP_TOKEN], np.int8), "tok_masked": np.array(masked, bool),
         "cand_tok": np.array([0, 0, 0, 1, 1]), "cand_var": np.array([0, 0, 0, 1, 2]), "cand_feat": cand_feat,
         "cand_admissible": np.ones(5, bool) if admissible is None else np.asarray(admissible, bool),
         "target": np.array([1, 0]), "loss_weight": np.array([1.0, 1.0], np.float32)}
    if with_global:
        g["global_feat"] = np.array([0.5], np.float32)
    return g


def graph_b(with_global=False, seed=1) -> dict:
    """4 variables, 3 rows, an isolated row (2) and an isolated variable (3). A GROUP token over {1, 2, 3}."""
    rng = np.random.default_rng(seed)
    cand_feat = rng.normal(size=(9, F_CAND)).astype(np.float32)
    cand_feat[2:5] = 0.0                                          # GROUP token: zeros by contract
    g = {"var_feat": rng.normal(size=(4, F_VAR)).astype(np.float32),
         "con_feat": rng.normal(size=(3, F_CON)).astype(np.float32),
         "edge_var": np.array([0, 1, 2, 1, 2]), "edge_con": np.array([0, 0, 0, 1, 1]),
         "edge_feat": rng.normal(size=(5, F_EDGE)).astype(np.float32),
         "tok_kind": np.array([VAR_TOKEN, GROUP_TOKEN, VAR_TOKEN], np.int8),
         "tok_masked": np.array([True, False, True]),
         "cand_tok": np.array([0, 0, 1, 1, 1, 2, 2, 2, 2]), "cand_var": np.array([0, 0, 1, 2, 3, 3, 3, 3, 3]),
         "cand_feat": cand_feat,
         "cand_admissible": np.array([True, True, True, False, True, True, True, True, True]),
         "target": np.array([0, 2, 3]), "loss_weight": np.array([0.5, 0.0, 2.0], np.float32)}
    if with_global:
        g["global_feat"] = np.array([0.25], np.float32)
    return g


def random_graph(seed: int, n_var: int, n_con: int, density: float, widths=(F_VAR, F_CON, F_EDGE, F_CAND),
                 scale: float = 1.0) -> dict:
    """Binary VAR tokens on a random bipartite graph with an isolated variable (0) and an isolated row (0)."""
    fv, fc, fe, fk = widths
    rng = np.random.default_rng(seed)
    A = rng.random((n_con, n_var)) < density
    A[0, :] = False
    A[:, 0] = False
    con, var = np.nonzero(A)
    adm = rng.random(2 * n_var) < 0.85
    adm[0::2] |= ~adm[1::2]                                       # every token keeps an admissible candidate
    target = np.where((rng.random(n_var) < 0.5) & adm[1::2], 1, np.where(adm[0::2], 0, 1))
    masked = rng.random(n_var) < 0.6
    masked[1] = True
    return {"var_feat": (scale * rng.normal(size=(n_var, fv))).astype(np.float32),
            "con_feat": (scale * rng.normal(size=(n_con, fc))).astype(np.float32),
            "edge_var": var, "edge_con": con,
            "edge_feat": (scale * rng.normal(size=(len(var), fe))).astype(np.float32),
            "tok_kind": np.full(n_var, VAR_TOKEN, np.int8), "tok_masked": masked,
            "cand_tok": np.repeat(np.arange(n_var), 2), "cand_var": np.repeat(np.arange(n_var), 2),
            "cand_feat": rng.normal(size=(2 * n_var, fk)).astype(np.float32), "cand_admissible": adm,
            "target": target, "loss_weight": (0.5 + rng.random(n_var)).astype(np.float32)}


def gated_cfg(**kw) -> DenoiserConfig:
    base = dict(F_var=F_VAR, F_con=F_CON, F_edge=F_EDGE, F_cand=F_CAND, F_global=F_GLOBAL, hidden=16, layers=3,
                head_hidden=16, encoder="gated")
    base.update(kw)
    return DenoiserConfig(**base)


def activate_sum(module: nn.Module, seed: int = 0) -> None:
    """Give every mean / sum scale a random nonzero value: at initialisation the sum path is off (scale 0)."""
    gen = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for name, p in module.named_parameters():
            if name.endswith("mean_scale") or name.endswith("sum_scale"):
                p.copy_(torch.empty_like(p).uniform_(-1.0, 1.0, generator=gen))


def encoder_args(b: GraphBatch, with_global: bool = False) -> tuple:
    return (b.var_feat, b.con_feat, b.edge_var, b.edge_con, b.edge_feat, b.var_batch, b.con_batch,
            b.global_feat if with_global else None)


def token_prob_sums(lp: torch.Tensor, b: GraphBatch) -> torch.Tensor:
    return segment_sum(torch.where(torch.isfinite(lp), torch.exp(lp), torch.zeros_like(lp)), b.cand_tok, b.N_tok)


# ---------------------------------------------------------------------------
# the module equals its definition
# ---------------------------------------------------------------------------
def reference_forward(enc: GatedBipartiteEncoder, var_feat, con_feat, edge_var, edge_con, edge_feat, var_batch=None,
                      con_batch=None, global_feat=None):
    """The written definition, per nonzero and per node, in float64.

    The gate is ONE linear map on the explicit concatenation [h_src, h_dst, e]. The sum and the mean run over
    each destination's incident nonzeros. Round r runs weight set r mod (number of sets). The edge state is
    updated after every round but the last from the rows -> variables gate pre-activation.
    """
    P = {k: v.detach().double() for k, v in enc.state_dict().items()}
    d = enc.hidden

    def lin(x, name):
        return x @ P[name + ".weight"].T + P[name + ".bias"]

    def ln(x, name):
        return F.layer_norm(x, (d,), P[name + ".weight"], P[name + ".bias"], eps=1e-5)

    def embed(x, name):
        return ln(lin(torch.relu(lin(x.double(), name + ".0.0")), name + ".0.2"), name + ".1")

    hv, hc, e = embed(var_feat, "var_in"), embed(con_feat, "con_in"), embed(edge_feat, "edge_in")
    if enc.use_global:
        g = lin(torch.relu(lin(global_feat.double(), "glob_in.0")), "glob_in.2")
        hv, hc = hv + g[var_batch], hc + g[con_batch]
    ev, ec = edge_var.tolist(), edge_con.tolist()

    def half(pre, h_src, h_dst, src, dst, e):
        Wg, bg = P[pre + ".gate.weight"], P[pre + ".gate.bias"]
        G = [Wg @ torch.cat([h_src[src[t]], h_dst[dst[t]], e[t]]) + bg for t in range(len(src))]
        out = []
        for i in range(h_dst.shape[0]):
            inc = [t for t in range(len(dst)) if dst[t] == i]
            S = h_dst.new_zeros(d)
            for t in inc:
                S = S + torch.sigmoid(G[t]) * (P[pre + ".msg.weight"] @ h_src[src[t]] + P[pre + ".msg.bias"])
            M = S / max(len(inc), 1)
            z = (P[pre + ".upd.weight"] @ h_dst[i] + P[pre + ".upd.bias"]
                 + P[pre + ".mean_scale"] * M + P[pre + ".sum_scale"] * S)
            out.append(h_dst[i] + torch.relu(F.layer_norm(z, (d,), P[pre + ".norm.weight"], P[pre + ".norm.bias"],
                                                          eps=1e-5)))
        return torch.stack(out), (torch.stack(G) if G else e.new_zeros((0, d)))

    n_sets = len(enc.rounds)
    for r in range(enc.layers):
        k = r % n_sets
        hc, _ = half(f"rounds.{k}.v2c", hv, hc, ev, ec, e)
        hv, G = half(f"rounds.{k}.c2v", hc, hv, ec, ev, e)
        if r < enc.layers - 1:
            e = e + torch.relu(ln(G, f"rounds.{k}.edge_norm"))
    return ln(hv, "out_norm"), hc


@pytest.mark.parametrize("layers,blocks,with_global", [(3, 0, False), (3, 0, True), (5, 2, False), (4, 1, True)])
def test_module_equals_its_written_definition(layers, blocks, with_global):
    b = GraphBatch.collate([graph_a(with_global=True), graph_b(with_global=True)])
    torch.manual_seed(0)
    enc = GatedBipartiteEncoder(F_VAR, F_CON, F_EDGE, hidden=8, layers=layers, blocks=blocks, F_global=F_GLOBAL,
                                use_global=with_global).double()
    gen = torch.Generator().manual_seed(7)
    with torch.no_grad():                                          # every parameter random: no term hides at its init
        for p in enc.parameters():
            p.copy_(torch.empty_like(p).normal_(0.0, 0.6, generator=gen))
    args = [a.double() if a is not None and a.is_floating_point() else a for a in encoder_args(b, with_global)]
    with torch.no_grad():
        hv, hc = enc(*args)
        rv, rc = reference_forward(enc, *args)
    assert hv.dtype == torch.float64 and hv.shape == (7, 8) and hc.shape == (5, 8)
    assert torch.allclose(hv, rv, rtol=1e-9, atol=1e-9) and torch.allclose(hc, rc, rtol=1e-9, atol=1e-9)
    # a graph without edges: every aggregate is 0 and the edge state is empty
    empty = list(args)
    empty[2], empty[3], empty[4] = args[2][:0], args[3][:0], args[4][:0]
    with torch.no_grad():
        hv0, hc0 = enc(*empty)
        rv0, rc0 = reference_forward(enc, *empty)
    assert torch.allclose(hv0, rv0, rtol=1e-9, atol=1e-9) and torch.allclose(hc0, rc0, rtol=1e-9, atol=1e-9)


def test_encoder_shapes_isolated_nodes_no_edges_and_validation():
    torch.manual_seed(0)
    b = GraphBatch.collate([graph_a(), graph_b()])                  # graph_b has an isolated row and variable
    enc = GatedBipartiteEncoder(F_VAR, F_CON, F_EDGE, hidden=16, layers=3)
    activate_sum(enc)
    hv, hc = enc(b.var_feat, b.con_feat, b.edge_var, b.edge_con, b.edge_feat)
    assert hv.shape == (7, 16) and hc.shape == (5, 16)
    assert torch.isfinite(hv).all() and torch.isfinite(hc).all()
    hv0, hc0 = enc(b.var_feat, b.con_feat, b.edge_var[:0], b.edge_con[:0], b.edge_feat[:0])
    assert torch.isfinite(hv0).all() and torch.isfinite(hc0).all()
    one = GraphBatch.from_numpy({**graph_a(), "var_feat": np.ones((3, F_VAR), np.float32)})
    assert torch.isfinite(enc(one.var_feat[:1], one.con_feat[:1], one.edge_var[:1], one.edge_con[:1],
                              one.edge_feat[:1])[0]).all()                                  # one variable, one row
    with pytest.raises(ValueError):
        enc(b.var_feat[:, :2], b.con_feat, b.edge_var, b.edge_con, b.edge_feat)
    with pytest.raises(ValueError):
        GatedBipartiteEncoder(F_VAR, F_CON, F_EDGE, use_global=True, F_global=0)
    for bad in (dict(layers=4, blocks=4), dict(layers=4, blocks=5), dict(layers=4, blocks=-1), dict(layers=0),
                dict(hidden=0), dict(dropout=1.0)):
        with pytest.raises(ValueError):
            GatedBipartiteEncoder(F_VAR, F_CON, F_EDGE, **bad)
    with pytest.raises(ValueError):                                  # use_global without its inputs
        GatedBipartiteEncoder(F_VAR, F_CON, F_EDGE, F_global=1, use_global=True)(
            b.var_feat, b.con_feat, b.edge_var, b.edge_con, b.edge_feat)


def test_global_feature_changes_the_output_only_when_enabled():
    g1, g2 = graph_a(with_global=True), graph_a(with_global=True)
    g2["global_feat"] = np.array([-3.0], np.float32)
    b1, b2 = GraphBatch.from_numpy(g1), GraphBatch.from_numpy(g2)
    off = Denoiser(gated_cfg(use_global=False), init_seed=1).eval()
    on = Denoiser(gated_cfg(use_global=True), init_seed=1).eval()
    with torch.no_grad():
        assert torch.equal(off(b1), off(b2))
        assert not torch.allclose(on(b1), on(b2))


# ---------------------------------------------------------------------------
# the denoiser with the gated encoder: candidate-head contract, -inf / NaN safety
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("blocks", [0, 1])
def test_candidate_head_contract(blocks):
    b = GraphBatch.collate([graph_a(), graph_b()])
    model = Denoiser(gated_cfg(gated_blocks=blocks), init_seed=0).eval()
    activate_sum(model)
    with torch.no_grad():
        logits = model(b)
        h_var, h_con = model.encode(b)
        manual = model.head(torch.cat([h_var[b.cand_var], model.phi(b.cand_feat)], dim=-1)).squeeze(-1)
        lp = model.log_probs(b)
    assert h_var.shape == (b.N_var, 16) and h_con.shape == (b.N_con, 16)
    assert logits.shape == (b.N_cand,) and logits.dtype == torch.float32
    # ONE shared head on [h_var[cand_var], phi(cand_feat)]. Inadmissible candidates exactly -inf after it
    assert torch.equal(logits[b.cand_admissible], manual[b.cand_admissible])
    assert torch.isfinite(logits[b.cand_admissible]).all()
    assert logits[~b.cand_admissible].tolist() == [float("-inf")]
    assert torch.allclose(token_prob_sums(lp, b), torch.ones(b.N_tok), atol=1e-6)
    assert torch.exp(lp[~b.cand_admissible]).tolist() == [0.0]
    for t in range(b.N_tok):
        sel = b.cand_tok == t
        assert torch.allclose(lp[sel], torch.log_softmax(logits[sel], 0), atol=1e-6)
    # GROUP alternatives (zero candidate features): permuting them permutes their log-probabilities
    g = graph_b()
    perm = np.array([2, 0, 1])
    g2 = dict(g)
    for key in ("cand_var", "cand_feat", "cand_admissible"):
        arr = np.array(g[key])
        arr[2:5] = arr[2:5][perm]
        g2[key] = arr
    with torch.no_grad():
        lp1, lp2 = model.log_probs(GraphBatch.from_numpy(g)), model.log_probs(GraphBatch.from_numpy(g2))
    assert torch.allclose(lp2[2:5], lp1[2:5][torch.as_tensor(perm)], atol=1e-6)
    assert torch.allclose(lp2[:2], lp1[:2], atol=1e-6) and torch.allclose(lp2[5:], lp1[5:], atol=1e-6)


@pytest.mark.parametrize("blocks", [0, 2])
def test_no_nan_with_dead_candidates_and_every_parameter_gets_a_gradient(blocks):
    adm = np.array([True, True, True, False, False])                   # the GROUP token is fully dead
    b = GraphBatch.collate([graph_a(masked=(True, False), admissible=adm), graph_b()])
    model = Denoiser(gated_cfg(layers=4, gated_blocks=blocks), init_seed=0)
    activate_sum(model)
    lp = model.log_probs(b)
    assert not torch.isnan(lp).any()
    assert lp[3:5].tolist() == [float("-inf"), float("-inf")]
    loss = Denoiser.masked_nll(lp, b)
    assert torch.isfinite(loss)
    loss.backward()
    for name, p in model.named_parameters():                           # no dead parameter (module docstrings)
        assert p.grad is not None and torch.isfinite(p.grad).all(), name
    bad = GraphBatch.from_numpy(graph_a(masked=(True, True), admissible=adm))
    with pytest.raises(ValueError):                                    # an inadmissible TARGET is a data bug
        Denoiser.masked_nll(model.log_probs(bad), bad)


def test_extreme_inputs_and_degrees_stay_finite():
    """A row joined to every one of 3 000 variables, features of magnitude ~1e3, the sum path fully on."""
    n = 3000
    rng = np.random.default_rng(5)
    g = random_graph(11, 40, 12, 0.3, scale=1e3)
    star = {**g, "var_feat": (1e3 * rng.normal(size=(n, F_VAR))).astype(np.float32),
            "con_feat": (1e3 * rng.normal(size=(2, F_CON))).astype(np.float32),
            "edge_var": np.arange(n), "edge_con": np.zeros(n, np.int64),
            "edge_feat": (1e3 * rng.normal(size=(n, F_EDGE))).astype(np.float32),
            "tok_kind": np.full(n, VAR_TOKEN, np.int8), "tok_masked": np.ones(n, bool),
            "cand_tok": np.repeat(np.arange(n), 2), "cand_var": np.repeat(np.arange(n), 2),
            "cand_feat": rng.normal(size=(2 * n, F_CAND)).astype(np.float32), "cand_admissible": np.ones(2 * n, bool),
            "target": np.zeros(n, np.int64), "loss_weight": np.ones(n, np.float32)}
    b = GraphBatch.collate([star, g])
    model = Denoiser(gated_cfg(layers=4), init_seed=3)
    with torch.no_grad():
        for name, p in model.named_parameters():
            if name.endswith("sum_scale"):
                p.fill_(1.0)
    lp = model.log_probs(b)
    assert torch.isfinite(lp[b.cand_admissible]).all()
    loss = Denoiser.masked_nll(lp, b)
    loss.backward()
    assert torch.isfinite(loss)
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)


# ---------------------------------------------------------------------------
# symmetry
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("blocks", [0, 2])
def test_permutation_equivariance_over_variables_rows_and_nonzeros(blocks):
    g = random_graph(3, 12, 7, 0.35)
    model = Denoiser(gated_cfg(layers=4, gated_blocks=blocks), init_seed=0).eval()
    activate_sum(model)
    b = GraphBatch.from_numpy(g)
    rng = np.random.default_rng(3)
    pv, pc, pe = rng.permutation(12), rng.permutation(7), rng.permutation(len(g["edge_var"]))
    iv, ic = np.argsort(pv), np.argsort(pc)                             # old index -> new index
    gv = {**g, "var_feat": g["var_feat"][pv], "edge_var": iv[g["edge_var"]], "cand_var": iv[g["cand_var"]]}
    gc = {**g, "con_feat": g["con_feat"][pc], "edge_con": ic[g["edge_con"]]}
    ge = {**g, "edge_var": g["edge_var"][pe], "edge_con": g["edge_con"][pe], "edge_feat": g["edge_feat"][pe]}
    with torch.no_grad():
        hv, hc = model.encode(b)
        lp = model.log_probs(b)
        for g2, var_perm, con_perm in ((gv, pv, None), (gc, None, pc), (ge, None, None)):
            b2 = GraphBatch.from_numpy(g2)
            hv2, hc2 = model.encode(b2)
            assert torch.allclose(hv2, hv if var_perm is None else hv[torch.as_tensor(var_perm)], atol=1e-5)
            assert torch.allclose(hc2, hc if con_perm is None else hc[torch.as_tensor(con_perm)], atol=1e-5)
            assert torch.allclose(model.log_probs(b2), lp, atol=1e-5)        # the candidate order is unchanged


def test_batch_independence():
    ga, gb, gr = graph_a(with_global=True), graph_b(with_global=True), random_graph(4, 9, 5, 0.4)
    gr["global_feat"] = np.array([0.1], np.float32)
    model = Denoiser(gated_cfg(layers=3, use_global=True), init_seed=2).eval()
    activate_sum(model)
    with torch.no_grad():
        packed = model.log_probs(GraphBatch.collate([ga, gr, gb]))
        alone = [model.log_probs(GraphBatch.from_numpy(x)) for x in (ga, gr, gb)]
    assert torch.allclose(packed, torch.cat(alone), atol=1e-6)


# ---------------------------------------------------------------------------
# weight tying
# ---------------------------------------------------------------------------
def _n(module: nn.Module) -> int:
    return sum(p.numel() for p in module.parameters())


def test_weight_tying_cycles_through_the_sets_at_a_fixed_parameter_count():
    enc8 = GatedBipartiteEncoder(F_VAR, F_CON, F_EDGE, hidden=16, layers=8, blocks=4)
    enc12 = GatedBipartiteEncoder(F_VAR, F_CON, F_EDGE, hidden=16, layers=12, blocks=4)
    assert len(enc8.rounds) == len(enc12.rounds) == 4
    assert _n(enc8) == _n(enc12) == gated_encoder_params(F_VAR, F_CON, F_EDGE, 16, 12, 4)
    assert all(enc12.round_block(r) is enc12.rounds[r % 4] for r in range(12))
    assert all(blk.edge_norm is not None for blk in enc12.rounds)       # every set is used before the last round
    untied = GatedBipartiteEncoder(F_VAR, F_CON, F_EDGE, hidden=16, layers=4)
    assert len(untied.rounds) == 4 and [blk.edge_norm is None for blk in untied.rounds] == [False] * 3 + [True]
    b = GraphBatch.collate([graph_a(), graph_b()])
    for enc, expected in ((enc12, [3, 3, 3, 3]), (GatedBipartiteEncoder(F_VAR, F_CON, F_EDGE, 16, 6, 4), [2, 2, 1, 1]),
                          (GatedBipartiteEncoder(F_VAR, F_CON, F_EDGE, 16, 5, 1), [5]), (untied, [1, 1, 1, 1])):
        calls = [0] * len(enc.rounds)
        hooks = [blk.register_forward_hook(lambda *a, k=k: calls.__setitem__(k, calls[k] + 1))
                 for k, blk in enumerate(enc.rounds)]
        with torch.no_grad():
            enc(b.var_feat, b.con_feat, b.edge_var, b.edge_con, b.edge_feat)
        for h in hooks:
            h.remove()
        assert calls == expected
    # tying changes the function: 12 rounds over 4 sets differ from the first 4 rounds alone
    torch.manual_seed(0)
    short = GatedBipartiteEncoder(F_VAR, F_CON, F_EDGE, hidden=16, layers=4)
    short.load_state_dict({k: v for k, v in enc12.state_dict().items() if not k.startswith("rounds.3.edge_norm")})
    with torch.no_grad():
        a = enc12(b.var_feat, b.con_feat, b.edge_var, b.edge_con, b.edge_feat)[0]
        s = short(b.var_feat, b.con_feat, b.edge_var, b.edge_con, b.edge_feat)[0]
    assert not torch.allclose(a, s)


# ---------------------------------------------------------------------------
# gradient checkpointing (TrainConfig.grad_checkpoint)
# ---------------------------------------------------------------------------
def _loss_and_grads(model, b, checkpointed: bool, seed: int = 0):
    model.encoder.grad_checkpoint = checkpointed
    model.train()
    model.zero_grad(set_to_none=True)
    torch.manual_seed(seed)                                             # the dropout masks
    loss = Denoiser.masked_nll(model.log_probs(b), b)
    loss.backward()
    return loss.detach().clone(), {n: p.grad.detach().clone() for n, p in model.named_parameters()}


@pytest.mark.parametrize("dropout,blocks", [(0.0, 0), (0.2, 0), (0.2, 2)])
def test_grad_checkpoint_gives_the_same_loss_and_gradients(dropout, blocks):
    b = GraphBatch.collate([graph_a(), graph_b(), random_graph(9, 10, 6, 0.4)])
    model = Denoiser(gated_cfg(layers=4, dropout=dropout, gated_blocks=blocks), init_seed=0)
    activate_sum(model)
    l0, g0 = _loss_and_grads(model, b, checkpointed=False)
    l1, g1 = _loss_and_grads(model, b, checkpointed=True)
    assert torch.isfinite(l0) and float(l0) > 0
    assert torch.allclose(l0, l1, rtol=1e-6, atol=0.0)
    assert g0.keys() == g1.keys()
    for n in g0:
        assert torch.allclose(g0[n], g1[n], rtol=1e-5, atol=1e-7), n


def test_grad_checkpoint_is_used_only_in_training_with_gradients(monkeypatch):
    calls = []
    real = gnn.checkpoint

    def spy(*a, **kw):
        calls.append(kw)
        return real(*a, **kw)
    monkeypatch.setattr(gnn, "checkpoint", spy)
    model = Denoiser(gated_cfg(layers=5, gated_blocks=2), init_seed=0)
    model.encoder.grad_checkpoint = True
    b = GraphBatch.collate([graph_a(), graph_b()])
    args = (b.var_feat, b.con_feat, b.edge_var, b.edge_con, b.edge_feat)
    model.eval()
    model.encoder(*args)
    with torch.no_grad():
        model.train()
        model.encoder(*args)
    assert calls == [], "inference (eval mode or no_grad) must never checkpoint"
    model.train()
    model.encoder(*args)
    assert len(calls) == 5                                              # one per ROUND
    assert all(kw["use_reentrant"] is False and kw["preserve_rng_state"] is True for kw in calls)
    assert "grad_checkpoint" not in model.state_dict() and "grad_checkpoint" not in model.cfg.to_dict()


# ---------------------------------------------------------------------------
# parameter counts at the default feature widths (F_var 19, F_con 15, F_edge 2, F_cand 5, head_hidden 128)
# ---------------------------------------------------------------------------
DEFAULT_GNN_PARAMS = 899_585                     # the 4-round mean-aggregation GNN, width 128 (the default model)


def _gated_params(hidden: int, layers: int, blocks: int) -> int:
    return Denoiser(DenoiserConfig(**REAL_WIDTHS, hidden=hidden, layers=layers, encoder="gated",
                                   gated_blocks=blocks), init_seed=0).n_params()


def test_default_model_count_and_the_closed_form_on_a_grid():
    assert Denoiser(DenoiserConfig(**REAL_WIDTHS), init_seed=0).n_params() == DEFAULT_GNN_PARAMS
    for hidden in (8, 24):
        for layers in (1, 2, 5):
            for blocks in range(0, layers):
                for use_global in (False, True):
                    enc = GatedBipartiteEncoder(19, 15, 2, hidden, layers, blocks, F_global=3, use_global=use_global)
                    assert _n(enc) == gated_encoder_params(19, 15, 2, hidden, layers, blocks, 3, use_global), \
                        (hidden, layers, blocks, use_global)


# ---------------------------------------------------------------------------
# configuration: registry, hash neutrality, validation, stored dicts
# ---------------------------------------------------------------------------
_OLD_GNN_KEYS = {"F_var", "F_con", "F_edge", "F_cand", "F_global", "hidden", "layers", "head_hidden", "dropout",
                 "use_global"}
_OLD_ATTN_KEYS = _OLD_GNN_KEYS | {"encoder", "heads", "ffn_mult", "attn_layers"}


def test_registry_and_denoiser_config():
    assert tuple(ENCODER_BUILDERS) == ENCODERS == ("gnn", "gated")
    base = dict(REAL_WIDTHS)
    # the stored dict of the graph network leaves out the encoder fields (they hold their defaults)
    assert set(DenoiserConfig(**base).to_dict()) == _OLD_GNN_KEYS
    gated = DenoiserConfig(**base, hidden=96, layers=12, encoder="gated", gated_blocks=4)
    d = gated.to_dict()
    assert set(d) == _OLD_ATTN_KEYS | {"gated_blocks"} and d["gated_blocks"] == 4
    assert DenoiserConfig.from_dict(d) == gated
    assert DenoiserConfig.from_dict({k: v for k, v in d.items() if k != "gated_blocks"}).gated_blocks == 0
    for bad in (dict(gated_blocks=1),                                   # gnn
                dict(encoder="transformer"), dict(encoder="hybrid", attn_layers=1),
                dict(encoder="gated", layers=4, gated_blocks=4), dict(encoder="gated", gated_blocks=-1),
                dict(encoder="gated", heads=8), dict(encoder="gated", attn_layers=1), dict(encoder="bogus")):
        with pytest.raises(ValueError):
            DenoiserConfig(**base, **bad)
    DenoiserConfig(**base, encoder="gated", hidden=90)                  # no head-divisibility rule for the gated encoder


def test_model_config_fields_are_hash_neutral_and_validated():
    recipe = ExperimentConfig.load_yaml(str(RECIPE_A))
    assert recipe.model.encoder == "gnn" and recipe.model.gated_blocks == 0
    assert "gated_blocks" not in recipe.hash_dict()["model"] and "encoder" not in recipe.hash_dict()["model"]
    assert recipe.to_dict()["model"]["gated_blocks"] == 0               # written by save_yaml like every field
    assert apply_overrides(recipe, ["model.gated_blocks=0"]).config_hash() == recipe.config_hash()
    gated = apply_overrides(recipe, ["model.encoder=gated", "model.layers=12", "model.hidden=96"])
    gated.validate()
    tied = apply_overrides(gated, ["model.gated_blocks=4"])
    tied.validate()
    assert len({recipe.config_hash(), gated.config_hash(), tied.config_hash()}) == 3
    apply_overrides(gated, ["model.hidden=90"]).validate()              # no divisibility rule
    for bad in (["model.gated_blocks=2"],                               # gnn
                ["model.encoder=transformer"],
                ["model.encoder=gated", "model.layers=4", "model.gated_blocks=4"],
                ["model.encoder=gated", "model.gated_blocks=-1"],
                ["model.encoder=gated", "model.attn_heads=8"], ["model.encoder=gated", "model.ffn_mult=2"],
                ["model.encoder=bogus"]):
        with pytest.raises(AssertionError):
            apply_overrides(recipe, bad).validate()
    with pytest.raises(AssertionError):
        apply_overrides(recipe, ["model.encoder=transformer"]).validate()
    with pytest.raises(AssertionError):
        apply_overrides(recipe, ["model.attn_heads=8"]).validate()


def test_make_model_builds_the_configured_encoder():
    from cgmde.train.train import make_model
    recipe = ExperimentConfig.load_yaml(str(RECIPE_A))
    feat = recipe.model.feature_config()
    base = make_model(recipe, feat, 0)
    assert isinstance(base.encoder, BipartiteEncoder) and base.n_params() == DEFAULT_GNN_PARAMS
    tied = apply_overrides(recipe, ["model.encoder=gated", "model.layers=12", "model.gated_blocks=4"])
    m = make_model(tied, feat, 0)
    assert isinstance(m.encoder, GatedBipartiteEncoder) and m.training
    assert (m.cfg.encoder, m.cfg.layers, m.cfg.gated_blocks, len(m.encoder.rounds)) == ("gated", 12, 4, 4)
    assert m.n_params() == _gated_params(128, 12, 4)
    a, b = make_model(tied, feat, 5), make_model(tied, feat, 5)          # init_seed: deterministic, global RNG untouched
    assert all(torch.equal(x, y) for x, y in zip(a.state_dict().values(), b.state_dict().values()))


# ---------------------------------------------------------------------------
# a tiny CPU training run through cgmde.train.train.train
# ---------------------------------------------------------------------------
def _greedy_cover(inst) -> np.ndarray | None:
    A = inst.A.tocsc()
    covered = np.zeros(inst.m, dtype=bool)
    x = np.zeros(inst.n)
    while not covered.all():
        gains = [(int((~covered[A.indices[A.indptr[j]:A.indptr[j + 1]]]).sum()) / max(1e-9, float(inst.c[j])), j)
                 for j in range(inst.n)]
        val, best = max(gains)
        if val <= 0:
            return None
        x[best] = 1.0
        covered[A.indices[A.indptr[best]:A.indptr[best + 1]]] = True
    return x


@pytest.fixture(scope="module")
def tiny_data(tmp_path_factory) -> Path:
    """Five 15 x 30 set-cover instances (four train, one val) with verified two-member pools (greedy, all-ones)."""
    from cgmde.data.dataset import update_manifest, write_instance
    from cgmde.data.pool import SolutionPool
    from cgmde.generators import ecole_gen
    root = tmp_path_factory.mktemp("gated_train_data")
    names: dict = {"train": [], "val": []}
    for seed in (1, 2, 3, 4, 5):
        inst = ecole_gen.sample("setcover", seed, n_rows=15, n_cols=30, density=0.2)
        X, objs = [], []
        for x in (_greedy_cover(inst), np.ones(inst.n)):
            if x is None:
                continue
            ok, info = inst.verify(np.asarray(x, dtype=np.float64))
            if ok:
                X.append(np.asarray(x, dtype=np.float64))
                objs.append(float(info["objective"]))
        pool = SolutionPool(np.asarray(X), np.asarray(objs), ["given"] * len(X), ref_status="feasible",
                            ref_obj=float(min(objs)))
        split = "val" if seed == 5 else "train"
        write_instance(root, "setcover", split, inst, pool)
        names[split].append(inst.name)
    for split, nm in names.items():
        update_manifest(root, "setcover", split, nm)
    return root


def tiny_gated_config(**train_kw) -> ExperimentConfig:
    cfg = reference_config()
    cfg.model = cfg.model.replace(hidden=16, layers=4, head_hidden=16, encoder="gated", gated_blocks=2)
    kw = dict(steps=40, warmup_steps=5, val_every=20, val_instances=1, val_budget_s=0.0, lr=1e-2, device="cpu",
              max_batch_instances=4, batch_nnz_cap=10_000, seed=0)
    kw.update(train_kw)
    cfg.train = cfg.train.replace(**kw)
    cfg.validate()
    return cfg


def test_tiny_training_run_learns_and_round_trips(tiny_data, tmp_path):
    from cgmde.train.data_loader import InstanceStore
    from cgmde.train.train import evaluate_nll, load_checkpoint, make_model, train, validation_examples
    cfg = tiny_gated_config()
    res = train(cfg, tiny_data, ["setcover"], tmp_path / "run", prefetch=0, log_every=1000)
    losses = np.asarray(res.losses, dtype=float)
    assert res.steps_done == 40 and np.all(np.isfinite(losses)) and np.all(losses >= 0.0)
    assert losses[-8:].mean() < losses[:8].mean(), f"loss did not decrease: {losses[:8]} -> {losses[-8:]}"
    assert res.config_hash == cfg.config_hash() and res.n_params == CPU_TINY_PARAMS
    model, ckpt_cfg, feat, meta = load_checkpoint(tmp_path / "run" / "last.pt", CPU)
    assert isinstance(model.encoder, GatedBipartiteEncoder) and len(model.encoder.rounds) == 2
    assert ckpt_cfg.config_hash() == meta["config_hash"] == cfg.config_hash()
    assert meta["denoiser_config"]["encoder"] == "gated" and meta["denoiser_config"]["gated_blocks"] == 2
    examples = validation_examples(InstanceStore(tiny_data, ["setcover"], "val", feat).build_all(), cfg, feat,
                                   seed=4321)
    before = evaluate_nll(make_model(cfg, feat, cfg.train.seed), examples, CPU, 10_000, 4)["nll_per_token"]
    after = evaluate_nll(model, examples, CPU, 10_000, 4)["nll_per_token"]
    assert math.isfinite(before) and math.isfinite(after) and after < before, f"no learning: {before} -> {after}"
    again, _, _, _ = load_checkpoint(tmp_path / "run" / "last.pt", CPU)
    batch = GraphBatch.collate([e["graph"] for e in examples], CPU)
    with torch.no_grad():
        assert torch.equal(model.log_probs(batch), again.log_probs(batch)), "a checkpoint round trip is bit-exact"


#: Parameters of tiny_gated_config's model (hidden 16, 4 rounds over 2 weight sets, head 16) at the real widths.
CPU_TINY_PARAMS = gated_encoder_params(19, 15, 2, 16, 4, 2) + (6 * 16 + 16 * 16 + 16) + (32 * 16 + 16 + 16 * 16 + 16 + 17)


def test_train_with_grad_checkpoint_matches_the_plain_run(tiny_data, tmp_path):
    from cgmde.train.train import train
    cfg = tiny_gated_config(steps=5, warmup_steps=1, val_every=5)
    a = train(cfg, tiny_data, ["setcover"], tmp_path / "plain", prefetch=0, log_every=1000)
    on = cfg.replace(train=cfg.train.replace(grad_checkpoint=True))
    b = train(on, tiny_data, ["setcover"], tmp_path / "ckpt", prefetch=0, log_every=1000)
    assert np.allclose(a.losses, b.losses, rtol=1e-5, atol=0.0)
    assert b.config_hash == on.config_hash() != a.config_hash
