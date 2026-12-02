"""Network-free chain control (`ProposalConfig.source`) and independent-chain timing.

Three kinds of guarantee are tested here:

* **Default-off, bit-identical.** The fields are hash-neutral at their defaults, so every
  configuration and checkpoint keeps its `config_hash` (literal values), and `source = "model"`
  samples fixed chains (a literal objective vector of an untrained tiny model).
* **The prior replaces the network and nothing else.** With a non-model source the network is
  never called (a stub that raises proves it), the prior maps LP values to probabilities as
  documented, it goes through the same masking / temperature machinery, and `lp_residual` is the
  one prior that changes from state to state.
* **Independent chains** change the accounting, never the chains.

Runs on the CPU with tiny instances. `torch.set_num_threads(1)` as in tests/test_controller.py.
"""
from __future__ import annotations

import importlib.util
import json
import math
from pathlib import Path

import numpy as np
import pytest
import torch

torch.set_num_threads(1)

from cgmde.config import (ExperimentConfig, ProposalConfig, apply_overrides,          # noqa: E402
                         reference_config, solver_free_config)
from cgmde.controller.propose import Proposer                                        # noqa: E402
from cgmde.eval.run import decode_samples                                            # noqa: E402
from cgmde.features import FeatureConfig, build_static, feature_widths, root_lp      # noqa: E402
from cgmde.generators import ecole_gen as ES                                             # noqa: E402
from cgmde.instance import Instance                                                  # noqa: E402
from cgmde.model.denoiser import Denoiser, DenoiserConfig                            # noqa: E402
from cgmde.propagate import Propagator                                               # noqa: E402
from cgmde.solver.lp import ResidualLP                                               # noqa: E402
from cgmde.state import PartialState                                                 # noqa: E402
from cgmde.utils.budget import Timers                                                # noqa: E402

ROOT = Path(__file__).resolve().parents[1]

#: A confidence-ordered 64-level sampler, as override strings.
CONF64T05 = ["controller.lp_witness_min_fixed_frac=1.0", "controller.proposal.block_cap_abs=1000000",
             "controller.proposal.block_cap_frac=0.0", "controller.proposal.reveal_policy=fixed_confidence",
             "controller.proposal.confidence=top_prob", "controller.proposal.n_levels=64",
             "controller.proposal.temperature=0.5"]
LV = ["controller.lp_witness_min_fixed_frac=1.0", "controller.proposal.reveal_policy=binomial_random"]
SOURCES = ("lp", "lp_residual", "marginal", "uniform")

# Literal values of the default configuration.
HEAD_EXPERIMENT_HASH = "2ce4e9ead336"
HEAD_PROPOSAL_HASH = "026a206337e9"
HEAD_CONTROLLER_HASH = "3c00bdbd0733"
HEAD_SAMPLE_KEYS = ["best_objective", "config_hash", "cover_cost", "cover_decisions", "cover_ones",
                    "feasible_ratio", "implied_cost", "implied_ones", "k", "lp_prunes",
                    "mean_feasible_objective", "model_cost", "model_ones", "n_complete_decodes",
                    "n_feasible", "n_feasible_by_chain", "n_guard_hit", "objectives", "rollbacks",
                    "seconds", "seconds_per_sample", "solution_sources", "timers"]


# ---------------------------------------------------------------------------
# fixtures and helpers
# ---------------------------------------------------------------------------
@pytest.fixture(scope="module")
def sc_inst() -> Instance:
    return ES.sample("setcover", 21, "default", n_rows=40, n_cols=80, density=0.1)


@pytest.fixture(scope="module")
def tiny_model() -> Denoiser:
    w = feature_widths(FeatureConfig())
    return Denoiser(DenoiserConfig(F_var=w["F_var"], F_con=w["F_con"], F_edge=w["F_edge"],
                                   F_cand=w["F_cand"], F_global=w["F_global"],
                                   hidden=32, layers=2, head_hidden=32), init_seed=0).eval()


def tiny_cfg() -> ExperimentConfig:
    cfg = solver_free_config()
    return cfg.replace(model=cfg.model.replace(hidden=32, layers=2, head_hidden=32))


class _NoNetwork:
    """A 'model' every use of which fails the test: the model-free control must never touch it."""

    training = False

    def log_probs(self, batch):
        raise AssertionError("the network was called under a model-free source")

    def eval(self):
        raise AssertionError("the network was touched under a model-free source")

    def train(self, mode: bool = True):
        raise AssertionError("the network was touched under a model-free source")


def mixed_instance() -> Instance:
    """One GROUP token (x0..x2), one binary VAR token (x3), one integer VAR token (x4 in 0..3)
    and a continuous x5, so every branch of the LP prior is exercised."""
    return Instance.from_rows(
        "mixed", [({0: 1, 1: 1, 2: 1}, "=", 1), ({3: 1, 4: 1, 5: 1}, ">=", 1)],
        c=[1.0, 2.0, 3.0, 1.0, 1.0, 1.0], lb=[0, 0, 0, 0, 0, 0], ub=[1, 1, 1, 1, 3, 10],
        is_int=[True, True, True, True, True, False], groups=[np.array([0, 1, 2])])


def proposer_for(inst: Instance, pc: ProposalConfig, lp_root, model=None, timers=None) -> Proposer:
    fc = FeatureConfig()
    real = root_lp(inst)
    static = build_static(inst, fc, *(real if real is not None else (None, None, None)))
    return Proposer(model, static, pc, fc, "cpu", timers or Timers(), lp_root=lp_root)


def cand_slice(p: Proposer, var: int) -> slice:
    t = int(p.tokens.var_token[var])
    return slice(int(p.offsets[t]), int(p.offsets[t + 1]))


def _script(name: str):
    spec = importlib.util.spec_from_file_location(f"cgmd_scripts_{name}", ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ---------------------------------------------------------------------------
# configuration: hash neutrality and validation
# ---------------------------------------------------------------------------
def test_new_fields_are_hash_neutral_at_their_defaults():
    assert ExperimentConfig().config_hash() == HEAD_EXPERIMENT_HASH
    assert reference_config().config_hash() == HEAD_EXPERIMENT_HASH
    assert ProposalConfig().config_hash() == HEAD_PROPOSAL_HASH
    assert ExperimentConfig().controller.config_hash() == HEAD_CONTROLLER_HASH
    pc = ProposalConfig()
    for key in ("source", "prior_rho", "prior_eps"):
        assert key in pc.to_dict() and key not in pc.hash_dict()
    # an explicit override TO the default keeps the default hash. A real change is on record
    same = apply_overrides(ExperimentConfig(), ["controller.proposal.source=model",
                                                "controller.proposal.prior_rho=0.05",
                                                "controller.proposal.prior_eps=1e-6"])
    assert same.config_hash() == HEAD_EXPERIMENT_HASH
    hashes = {apply_overrides(ExperimentConfig(), [f"controller.proposal.source={s}"]).config_hash()
              for s in SOURCES}
    assert len(hashes) == len(SOURCES) and HEAD_EXPERIMENT_HASH not in hashes
    assert apply_overrides(ExperimentConfig(), ["controller.proposal.prior_rho=0.03"]).config_hash() \
        != HEAD_EXPERIMENT_HASH


def test_validate_rejects_a_bad_source_rho_or_eps():
    for bad in (["controller.proposal.source=gnn"], ["controller.proposal.prior_rho=0"],
                ["controller.proposal.prior_rho=1.5"], ["controller.proposal.prior_eps=0"],
                ["controller.proposal.prior_eps=0.7"]):
        with pytest.raises(AssertionError):
            apply_overrides(ExperimentConfig(), bad).validate()
    apply_overrides(ExperimentConfig(), ["controller.proposal.source=marginal",
                                         "controller.proposal.prior_rho=0.03"]).validate()
    # the Proposer refuses an unknown source even when validate() was skipped
    inst = mixed_instance()
    with pytest.raises(ValueError, match="source"):
        proposer_for(inst, ProposalConfig(source="gnn"), None)


# ---------------------------------------------------------------------------
# the priors
# ---------------------------------------------------------------------------
def test_lp_prior_maps_lp_values_to_probabilities():
    inst = mixed_instance()
    eps = 1e-6
    x = np.array([0.2, 0.7, 0.1, 0.3, 1.4, 5.0])
    timers = Timers()
    p = proposer_for(inst, ProposalConfig(source="lp", prior_eps=eps), (x, None, None), timers=timers)
    state = PartialState(inst)
    pred = p.predict([state])[0]
    P = np.exp(pred.log_p)
    assert P[cand_slice(p, 0)] == pytest.approx([0.2, 0.7, 0.1], abs=1e-12)      # group alternatives
    s3 = cand_slice(p, 3)
    vals3 = p.tokens.cand_values[s3]
    assert P[s3][vals3 == 1][0] == pytest.approx(0.3, abs=1e-12)                # binary: p(1) = x
    w4 = np.array([eps, 0.6, 0.4, eps])                                          # x4 = 1.4 over {0..3}
    assert P[cand_slice(p, 4)] == pytest.approx(w4 / w4.sum(), abs=1e-12)
    prop = p.proposal_distribution(pred, state)
    assert prop[s3][vals3 == 1][0] == pytest.approx(0.3, abs=1e-12)              # T = 1
    # temperature applies on top: p(1)^2 / (p(1)^2 + p(0)^2) at T = 0.5
    p05 = proposer_for(inst, ProposalConfig(source="lp", temperature=0.5), (x, None, None))
    prop05 = p05.proposal_distribution(p05.predict([state])[0], state)
    assert prop05[s3][vals3 == 1][0] == pytest.approx(0.09 / (0.09 + 0.49), abs=1e-12)
    # x = 0 gives exactly eps before temperature
    x0 = x.copy()
    x0[3] = 0.0
    pz = proposer_for(inst, ProposalConfig(source="lp", prior_eps=eps), (x0, None, None))
    Pz = np.exp(pz.predict([state])[0].log_p)
    assert Pz[s3][vals3 == 1][0] == pytest.approx(eps, rel=1e-9)
    # accounting: no network, one prior per fresh state, charged to 'other'
    assert p.model_calls == 0 and p.prior_calls == 1
    assert timers.calls["model"] == 0 and timers.seconds["model"] == 0.0 and timers.calls["other"] == 1
    p.predict([state])
    assert p.prior_calls == 1 and p.cache_hits == 1                              # cached like the model


def test_prior_is_never_read_on_a_visible_token():
    inst = mixed_instance()
    x = np.array([0.2, 0.7, 0.1, 0.3, 1.4, 5.0])
    p = proposer_for(inst, ProposalConfig(source="lp"), (x, None, None))
    state = PartialState(inst)
    t3 = int(p.tokens.var_token[3])
    s3 = cand_slice(p, 3)
    a1 = int(np.nonzero(p.tokens.cand_values[s3] == 1)[0][0])
    ev, _ = Propagator(inst).try_block(state, [(t3, a1)])
    assert state.fixed[t3] == a1
    pred = p.predict([state])[0]
    assert np.all(pred.log_p[s3] == -np.inf)
    assert np.all(p.proposal_distribution(pred, state)[s3] == 0.0)
    assert np.exp(pred.log_p[cand_slice(p, 0)]) == pytest.approx([0.2, 0.7, 0.1], abs=1e-12)


def test_marginal_and_uniform_priors():
    inst = mixed_instance()
    state = PartialState(inst)
    pm = proposer_for(inst, ProposalConfig(source="marginal", prior_rho=0.2), None)
    P = np.exp(pm.predict([state])[0].log_p)
    s3 = cand_slice(pm, 3)
    assert P[s3][pm.tokens.cand_values[s3] == 1][0] == pytest.approx(0.2, abs=1e-12)
    assert P[cand_slice(pm, 0)] == pytest.approx([1 / 3] * 3, abs=1e-12)        # not a binary VAR token
    assert P[cand_slice(pm, 4)] == pytest.approx([0.25] * 4, abs=1e-12)
    pu = proposer_for(inst, ProposalConfig(source="uniform"), None)
    Pu = np.exp(pu.predict([state])[0].log_p)
    assert Pu[s3] == pytest.approx([0.5, 0.5], abs=1e-12)
    assert Pu[cand_slice(pu, 4)] == pytest.approx([0.25] * 4, abs=1e-12)


def test_lp_sources_need_a_root_lp():
    inst = mixed_instance()
    for src in ("lp", "lp_residual"):
        with pytest.raises(ValueError, match="root-LP"):
            proposer_for(inst, ProposalConfig(source=src), None)
        with pytest.raises(ValueError, match="root-LP"):
            proposer_for(inst, ProposalConfig(source=src), (None, None, None))


def test_lp_residual_prior_changes_after_a_decision_and_the_static_one_does_not(sc_inst):
    x_root = root_lp(sc_inst)[0]
    v = int(np.argmax(x_root))                      # a column the root LP uses: zeroing it moves the LP
    assert x_root[v] > 0.5
    priors = {}
    for src in ("lp", "lp_residual"):
        timers = Timers()
        p = proposer_for(sc_inst, ProposalConfig(source=src), root_lp(sc_inst), timers=timers)
        state = PartialState(sc_inst)
        before = p.predict([state])[0]
        t = int(p.tokens.var_token[v])
        o = int(p.offsets[t])
        a0 = int(np.nonzero(p.tokens.cand_values[o:o + 2] == 0)[0][0])
        ev, _ = Propagator(sc_inst).try_block(state, [(t, a0)])
        after = p.predict([state])[0]
        # compare on the tokens that are masked with both candidates admissible in both states
        live = (before.tok_masked & after.tok_masked & (before.n_admissible == 2) & (after.n_admissible == 2))
        sel = live[p.cand_tok]
        priors[src] = (before.log_p[sel], after.log_p[sel])
        assert p.prior_calls == 2 and p.model_calls == 0 and timers.calls["model"] == 0
        if src == "lp_residual":
            assert timers.calls["lp"] == 2                  # one residual solve per fresh state
            assert p.prior_lp_fallbacks == 0
    b, a = priors["lp"]
    np.testing.assert_array_equal(b, a)                     # static: identical between states
    b, a = priors["lp_residual"]
    assert np.max(np.abs(np.exp(b) - np.exp(a))) > 1e-3     # iterative: re-solved on the new bounds


def test_residual_lp_solve_x():
    inst = ES.sample("setcover", 3, "default", n_rows=15, n_cols=30, density=0.2)
    lp = ResidualLP(inst)
    x = lp.solve_x(inst.lb, inst.ub, 1.0)
    assert x is not None and x.shape == (inst.n,)
    assert lp.x is None and lp.duals is None and lp.bound is None     # the check's attributes untouched
    ev = lp.check(inst.lb, inst.ub, None, 1.0)
    assert float(inst.c @ x) == pytest.approx(ev.info["lp_obj"], rel=1e-7, abs=1e-7)
    assert np.all(inst.A @ x >= inst.b - 1e-7)
    ub = inst.ub.copy()
    lb = inst.lb.copy()
    lb[0], ub[0] = 1.0, 0.0                                           # empty working domain
    assert lp.solve_x(lb, ub, 1.0) is None
    with pytest.raises(ValueError):
        lp.solve_x(inst.lb, inst.ub, 0.0)


# ---------------------------------------------------------------------------
# decode_samples
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("source", SOURCES)
def test_model_free_decode_never_calls_the_network(sc_inst, source, monkeypatch):
    import cgmde.controller.propose as propose

    def _no_graph(*a, **k):
        raise AssertionError("a graph was built under a model-free source")
    monkeypatch.setattr(propose, "build_graph_dict", _no_graph)
    over = CONF64T05 + [f"controller.proposal.source={source}", "controller.proposal.prior_rho=0.03"]
    r = decode_samples(sc_inst, 3, model=_NoNetwork(), cfg=apply_overrides(tiny_cfg(), over), device="cpu",
                       seed=0)
    assert r["n_feasible"] == 3 and r["n_feasible_by_chain"] == 3
    assert r["timers"]["n_model"] == 0 and r["timers"]["t_model"] == 0.0
    assert r["prior_calls"] > 0
    assert ("prior_lp_fallbacks" in r) == (source == "lp_residual")
    assert "independent_chains" not in r
    for o in r["objectives"]:
        assert o is not None and math.isfinite(o)


def test_lp_source_computes_the_root_lp_when_the_features_do_not(sc_inst):
    cfg = tiny_cfg()
    cfg = cfg.replace(model=cfg.model.replace(lp_features=False))
    r = decode_samples(sc_inst, 2, model=_NoNetwork(),
                       cfg=apply_overrides(cfg, CONF64T05 + ["controller.proposal.source=lp"]), device="cpu")
    assert r["n_feasible"] == 2 and r["prior_calls"] > 0


def test_source_model_samples_the_same_chains_as_before(sc_inst, tiny_model):
    """Fixed-seed objective vectors of an untrained tiny model (CPU, 1 thread) on the Ecole draw of the fixture
    instance, with the network-call counts and the config hashes."""
    for over, objs, n_model, h in ((CONF64T05, [1890.0, 2029.0, 1873.0, 2153.0], 246, "84a303b1fe7c"),
                                   (LV, [2136.0, 1795.0, 2505.0, 1817.0], 126, "6ac6f14846da")):
        r = decode_samples(sc_inst, 4, model=tiny_model, cfg=apply_overrides(tiny_cfg(), over),
                           device="cpu", seed=3)
        assert r["objectives"] == objs
        assert r["timers"]["n_model"] == n_model and r["timers"]["n_other"] == 0
        assert r["config_hash"] == h
        assert sorted(r) == HEAD_SAMPLE_KEYS          # no new keys in the block when everything is off


def test_independent_chains_change_the_accounting_not_the_chains(sc_inst, tiny_model, monkeypatch):
    import cgmde.controller.decode as decode_mod
    cfg = apply_overrides(tiny_cfg(), CONF64T05)
    shared = decode_samples(sc_inst, 4, model=tiny_model, cfg=cfg, device="cpu", seed=3)
    levels = []
    real = decode_mod.decode_attempt

    def spy(*a, **k):
        res = real(*a, **k)
        levels.append(int(res.stats["levels"]))
        return res
    monkeypatch.setattr(decode_mod, "decode_attempt", spy)
    indep = decode_samples(sc_inst, 4, model=tiny_model, cfg=cfg, device="cpu", seed=3, independent_chains=True)
    assert indep["objectives"] == shared["objectives"]
    assert indep["independent_chains"] is True and "independent_chains" not in shared
    assert len(levels) == 4
    assert indep["timers"]["n_model"] == sum(levels)          # every level of every chain paid its pass
    assert indep["timers"]["n_model"] > shared["timers"]["n_model"]
    assert sorted(set(indep) - {"independent_chains"}) == HEAD_SAMPLE_KEYS


def test_sample_chains_independent_chains_flag_end_to_end(tmp_path, monkeypatch):
    """`--independent-chains` leaves every row unchanged apart from the flag and the cost columns,
    and a model-free variant runs through the script with zero network calls."""
    from cgmde.data.dataset import update_manifest, write_instance
    from cgmde.train.train import make_model, save_checkpoint

    root = tmp_path / "ds"
    insts = [ES.sample("setcover", s, "default", n_rows=12, n_cols=24, density=0.25) for s in (1, 2)]
    for inst in insts:
        write_instance(root, "sc", "test", inst, None)
    update_manifest(root, "sc", split="test", names=[i.name for i in insts])
    cfg = reference_config()
    cfg.model = cfg.model.replace(hidden=16, layers=2, head_hidden=16)
    feat = cfg.model.feature_config()
    ckpt = tmp_path / "m.pt"
    save_checkpoint(ckpt, make_model(cfg, feat, 0).eval(), cfg, feat, 1, 0, 0.0, 0.0, None)
    sc = _script("sample_chains")
    n_threads = torch.get_num_threads()
    rows = {}
    try:
        for tag, extra in (("plain", []), ("indep", ["--independent-chains"])):
            argv = ["sample_chains.py", "--allow-test", "--spec", f"sc:{root}:{ckpt}",
                    "--variant", "conf", *CONF64T05,
                    "--variant", "mf", *CONF64T05, "controller.proposal.source=marginal",
                    "controller.proposal.prior_rho=0.1",
                    "--k", "3", "--threads", "1", "--out", str(tmp_path / tag)] + extra
            monkeypatch.setattr("sys.argv", argv)
            assert sc.main() == 0
            rows[tag] = [json.loads(x) for x in (tmp_path / f"{tag}_shard0.jsonl").read_text().splitlines()]
    finally:
        torch.set_num_threads(n_threads)

    def strip(r):
        r = json.loads(json.dumps(r))
        r["samples"].pop("independent_chains", None)
        r["samples"].pop("prior_calls", None)       # accounting too: each chain rebuilds its priors
        for key in ("seconds", "seconds_per_sample", "timers"):
            r["samples"].pop(key)
        return r
    assert len(rows["plain"]) == len(rows["indep"]) == 4
    assert [strip(r) for r in rows["plain"]] == [strip(r) for r in rows["indep"]]
    for r in rows["plain"]:
        assert "independent_chains" not in r["samples"]
    for r in rows["indep"]:
        assert r["samples"]["independent_chains"] is True
    for tag in rows:
        for r in rows[tag]:
            s = r["samples"]
            if r["variant"] == "mf":
                assert s["timers"]["n_model"] == 0 and s["prior_calls"] > 0 and s["n_feasible"] == 3
            else:
                assert s["timers"]["n_model"] > 0 and "prior_calls" not in s


