"""Evaluation runner: the K-sample chains, the row schema and the trust-region arm."""
import json
import numpy as np

from cgmde.eval.run import build_arm, evaluate_dataset, evaluate_instance, row_for, select_instances
from cgmde.search.result import ArmResult
from cgmde.data.dataset import update_manifest, write_instance
from cgmde.generators import ecole_gen as ES


def test_row_schema_keys():
    inst = ES.sample("setcover", 1, "default", n_rows=8, n_cols=16, density=0.3)
    arm = ArmResult(arm="chain_trust_region", x=None, objective=None, status="none")
    r = row_for(inst, "sc", arm, 10.0, 0, 0, "abc123", {"ref_obj": 5.0}, 0.1)
    for k in ("family", "instance", "n", "m", "n_tokens", "arm", "budget_s", "decode_seed",
              "train_seed", "config_hash", "found", "objective", "t_first", "trace", "wall",
              "timers", "realised", "reference", "status", "error"):
        assert k in r, f"missing {k}"
    assert json.dumps(r)                      # JSON-serialisable


def test_unknown_arm_raises():
    import pytest
    with pytest.raises(KeyError):
        build_arm("no_such_arm")


def test_decode_samples_produces_k_independent_chains():
    """K-sample decoding: k complete reverse chains, each verified on the ORIGINAL instance.

    The two properties that matter are that there are exactly k of them and that they are
    genuinely INDEPENDENT. The second is not free: `decode_samples` shares one `Proposer` across
    the k samples so the network is not re-evaluated on states two samples share, and if that
    cache collapsed the chains this would silently report k copies of one sample and a
    meaningless feasible ratio.
    """
    import pytest
    torch = pytest.importorskip("torch")
    from cgmde.config import solver_free_config
    from cgmde.eval.run import decode_samples
    from cgmde.features import FeatureConfig, feature_widths
    from cgmde.model.denoiser import Denoiser, DenoiserConfig

    inst = ES.sample("setcover", 21, "default", n_rows=40, n_cols=80, density=0.1)
    cfg = solver_free_config()
    cfg = cfg.replace(model=cfg.model.replace(hidden=32, layers=2, head_hidden=32))
    w = feature_widths(FeatureConfig())
    model = Denoiser(DenoiserConfig(F_var=w["F_var"], F_con=w["F_con"], F_edge=w["F_edge"],
                                    F_cand=w["F_cand"], F_global=w["F_global"],
                                    hidden=32, layers=2, head_hidden=32), init_seed=0).eval()
    n_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        r = decode_samples(inst, 8, model=model, cfg=cfg, device="cpu", seed=0)
    finally:
        torch.set_num_threads(n_threads)

    assert r["k"] == 8 and len(r["objectives"]) == 8
    assert 0.0 <= r["feasible_ratio"] <= 1.0
    assert r["n_feasible"] == sum(o is not None for o in r["objectives"])
    feas = [o for o in r["objectives"] if o is not None]
    assert feas, "no sample was feasible, so nothing was actually exercised"
    assert len(set(feas)) > 1, "the k samples collapsed to one value: the proposer cache is " \
                               "not being varied by the per-sample RNG"
    assert r["best_objective"] == min(feas)
    assert r["mean_feasible_objective"] == pytest.approx(sum(feas) / len(feas))
    # every reported objective must be the ORIGINAL instance's objective of a verified solution
    for o in feas:
        assert np.isfinite(o)
    assert r["seconds_per_sample"] > 0


def test_decode_samples_is_reproducible_for_a_given_seed():
    """A sample set has no wall-clock stopping rule (only a guard that never binds here), so it IS reproducible."""
    import pytest
    pytest.importorskip("torch")
    from cgmde.config import solver_free_config
    from cgmde.eval.run import decode_samples
    from cgmde.features import FeatureConfig, feature_widths
    from cgmde.model.denoiser import Denoiser, DenoiserConfig

    inst = ES.sample("indset", 22, "default", n_nodes=40, affinity=4)
    cfg = solver_free_config()
    cfg = cfg.replace(model=cfg.model.replace(hidden=32, layers=2, head_hidden=32))
    w = feature_widths(FeatureConfig())
    model = Denoiser(DenoiserConfig(F_var=w["F_var"], F_con=w["F_con"], F_edge=w["F_edge"],
                                    F_cand=w["F_cand"], F_global=w["F_global"],
                                    hidden=32, layers=2, head_hidden=32), init_seed=0).eval()
    a = decode_samples(inst, 5, model=model, cfg=cfg, device="cpu", seed=4)
    b = decode_samples(inst, 5, model=model, cfg=cfg, device="cpu", seed=4)
    assert a["objectives"] == b["objectives"]
    c = decode_samples(inst, 5, model=model, cfg=cfg, device="cpu", seed=5)
    assert c["objectives"] != a["objectives"], "a different seed must give a different sample set"


def test_decode_samples_completes_chains_under_a_stored_checkpoint_config():
    """The K-sample unit is a COMPLETE chain under the configuration a checkpoint stores.

    Every checkpoint stores ``m_stop_frac = 0.2``, which the chain does not read, and the samples
    block records the hash of `sampling_config` (both residual-threshold fields at 0). The LP
    witness is forbidden here so that only a chain the reverse process completed itself can count.
    """
    import pytest
    pytest.importorskip("torch")
    from cgmde.config import ExperimentConfig
    from cgmde.eval.run import decode_samples
    from cgmde.features import FeatureConfig, feature_widths
    from cgmde.model.denoiser import Denoiser, DenoiserConfig

    inst = ES.sample("setcover", 24, "default", n_rows=60, n_cols=200, density=0.08)
    cfg = ExperimentConfig()                            # m_stop_frac > 0, as every checkpoint stores
    assert cfg.controller.m_stop_frac > 0
    cfg = cfg.replace(model=cfg.model.replace(hidden=32, layers=2, head_hidden=32),
                      controller=cfg.controller.replace(lp_witness_min_fixed_frac=1.0))
    w = feature_widths(FeatureConfig())
    model = Denoiser(DenoiserConfig(F_var=w["F_var"], F_con=w["F_con"], F_edge=w["F_edge"],
                                    F_cand=w["F_cand"], F_global=w["F_global"],
                                    hidden=32, layers=2, head_hidden=32), init_seed=0).eval()
    r = decode_samples(inst, 4, model=model, cfg=cfg, device="cpu", seed=0)
    assert r["n_complete_decodes"] > 0, "no chain ran to completion"
    assert r["n_feasible"] > 0
    # With the witness forbidden, every feasible sample is one the chain completed itself, even
    # when the final block's LP check (not `decode_full`) is what accepted it.
    assert r["n_feasible_by_chain"] == r["n_feasible"]
    assert sum(r["solution_sources"].values()) == r["n_feasible"]
    assert len(r["implied_ones"]) == 4 and len(r["implied_cost"]) == 4
    assert all(c >= 0 for c in r["implied_cost"]) and r["cover_decisions"] == 0
    solver_free = cfg.replace(controller=cfg.controller.replace(m_stop_frac=0.0, m_stop_min=0))
    assert r["config_hash"] == solver_free.config_hash(), \
        "the samples block must record the configuration it actually sampled with"


def test_decode_samples_provenance_counters_add_up_to_the_objective():
    """Per chain, model + cover + implied value-1 tokens are every value-1 token of the final state.

    On set cover every variable is a binary token, so for a complete chain the three costs add up
    to the objective exactly. With cover decisions off, cover_* stay zero.
    """
    import pytest
    torch = pytest.importorskip("torch")
    from cgmde.config import apply_overrides, solver_free_config
    from cgmde.eval.run import decode_samples
    from cgmde.features import FeatureConfig, feature_widths
    from cgmde.model.denoiser import Denoiser, DenoiserConfig

    inst = ES.sample("setcover", 21, "default", n_rows=40, n_cols=80, density=0.1)
    cfg = solver_free_config()
    cfg = cfg.replace(model=cfg.model.replace(hidden=32, layers=2, head_hidden=32))
    w = feature_widths(FeatureConfig())
    model = Denoiser(DenoiserConfig(F_var=w["F_var"], F_con=w["F_con"], F_edge=w["F_edge"],
                                    F_cand=w["F_cand"], F_global=w["F_global"],
                                    hidden=32, layers=2, head_hidden=32), init_seed=0).eval()
    off = ["controller.lp_witness_min_fixed_frac=1.0", "controller.proposal.reveal_policy=binomial_random"]
    n_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        runs = [(decode_samples(inst, 4, model=model, cfg=apply_overrides(cfg, over), device="cpu", seed=3), cover)
                for over, cover in ((off, False),
                                    (off + ["controller.proposal.cover_decisions=1000",
                                            "controller.proposal.cover_max_support=6"], True))]
    finally:
        torch.set_num_threads(n_threads)
    for r, cover in runs:
        for key in ("model_ones", "model_cost", "cover_ones", "cover_cost", "implied_ones", "implied_cost",
                    "lp_prunes", "rollbacks"):
            assert len(r[key]) == 4, key
        assert r["n_feasible"] > 0
        for o, mc, cc, ic in zip(r["objectives"], r["model_cost"], r["cover_cost"], r["implied_cost"]):
            if o is not None:
                assert o == pytest.approx(mc + cc + ic, abs=1e-9)
        if cover:
            assert sum(r["cover_ones"]) > 0 and all(c > 0 for c in r["cover_cost"] if c)
        else:
            assert r["cover_ones"] == [0] * 4 and r["cover_cost"] == [0.0] * 4
        assert all(v >= 0 for v in r["lp_prunes"] + r["rollbacks"])


# --------------------------------------------------------------------------- trust-region arms
def _tiny(hidden=32):
    from cgmde.config import solver_free_config
    from cgmde.features import FeatureConfig, feature_widths
    from cgmde.model.denoiser import Denoiser, DenoiserConfig
    cfg = solver_free_config()
    cfg = cfg.replace(model=cfg.model.replace(hidden=hidden, layers=2, head_hidden=hidden))
    w = feature_widths(FeatureConfig())
    model = Denoiser(DenoiserConfig(F_var=w["F_var"], F_con=w["F_con"], F_edge=w["F_edge"],
                                    F_cand=w["F_cand"], F_global=w["F_global"],
                                    hidden=hidden, layers=2, head_hidden=hidden), init_seed=0).eval()
    return model, cfg


def test_select_instances_first_instance_and_shards():
    """first_instance = 0 starts at the first instance. Instances 75-99 over two shards cover each index once."""
    for n, sh, ns, mx in [(10, 0, 1, None), (10, 1, 3, None), (10, 2, 3, 2), (7, 0, 2, 3)]:
        assert select_instances(n, sh, ns, mx) == [i for i in range(n) if i % ns == sh][:mx or None]
    a, b = select_instances(100, 0, 2, None, 75), select_instances(100, 1, 2, None, 75)
    assert sorted(a + b) == list(range(75, 100)) and not set(a) & set(b) and a[0] == 75 and b[0] == 76
    assert select_instances(100, 0, 1, 25, 25) == list(range(25, 50))
    import pytest
    with pytest.raises(ValueError):
        select_instances(10, 0, 1, None, -1)


# ---------------------------------------------------------------------------
# the trust-region arm (CGMD-IP + TR)
# ---------------------------------------------------------------------------
def _dataset(tmp_path, seeds=(31, 32)):
    from cgmde.data.dataset import update_manifest, write_instance
    root = str(tmp_path / "ds")
    names = []
    for s in seeds:
        inst = ES.sample("setcover", s, "default", n_rows=10, n_cols=20, density=0.3)
        write_instance(root, "sc", "test", inst, None)
        names.append(inst.name)
    update_manifest(root, "sc", split="test", names=names)
    return root, names


def test_chain_trust_region_through_the_dispatch():
    """Variants of chain_trust_region carry the trust-region and chain fields, a `tr-v1-` config hash
    that follows the parameters, no K-sample block, and their base arm / overrides."""
    import pytest
    torch = pytest.importorskip("torch")
    from cgmde.config import apply_overrides
    from cgmde.eval.run import sampling_config, tr_config_hash
    from cgmde.search.trust_region import TrustRegionParams

    inst = ES.sample("setcover", 25, "default", n_rows=20, n_cols=40, density=0.15)
    model, cfg = _tiny()
    ctl = ["controller.lp_witness_min_fixed_frac=1.0"]
    vcfg = apply_overrides(cfg, ctl)
    variants = {"tr_is": ("chain_trust_region", vcfg, ctl + ["tr.preset=IS"]),
                "tr_frac": ("chain_trust_region", vcfg, ctl + ["tr.units=frac", "tr.k0=0.5", "tr.k1=0.01",
                                                               "tr.delta=0"])}
    params = {"tr_is": TrustRegionParams(preset="IS"),
              "tr_frac": TrustRegionParams(units="frac", k0=0.5, k1=0.01, delta=0.0)}
    n_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        rows = evaluate_instance(inst, "sc", ["tr_is", "tr_frac"], [1.0], [0], model=model, cfg=cfg,
                                 variants=variants, arm_params=params, log=lambda *a: None)
        again = evaluate_instance(inst, "sc", ["tr_is"], [1.0], [0], model=model, cfg=cfg,
                                  variants=variants, arm_params=params, log=lambda *a: None)
    finally:
        torch.set_num_threads(n_threads)
    by = {r["arm"]: r for r in rows}
    assert set(by) == {"tr_is", "tr_frac"}
    for name, r in by.items():
        assert r["status"] != "error", (name, r["error"])
        assert json.dumps(r)
        assert r["base_arm"] == "chain_trust_region" and r["samples"] is None
        assert r["config_hash"].startswith("tr-v1-")
        assert r["overrides"] == variants[name][2]
        rr = r["realised"]
        for k in ("tr_version", "tr_emphasis", "tr_release", "stages", "incumbent_phase",
                  "fell_back_to_solver", "solver_seconds", "t_build", "t_select", "tr_centre_source",
                  "tr_n_bin", "tr_n_general_int", "tr_n_cont", "solver_status", "scip_status",
                  "chain_seconds", "chain_n_started", "chain_n_complete", "chain_objectives",
                  "chain_best_obj", "chain_stop", "chain_model_calls", "chain_config_hash",
                  "warm_accepted", "tr_rank", "t_model_rank", "tr_marginals", "tr_centre_obj"):
            assert k in rr, (name, k)
        if rr["tr_centre_source"] != "none":
            for k in ("tr_k0", "tr_k1", "tr_delta", "tr_n_constrained", "tr_rhs", "tr_sel_hash",
                      "tr_closed", "tr_dist_final", "tr_preset", "tr_units"):
                assert k in rr, (name, k)
        assert rr["chain_config_hash"] == sampling_config(vcfg).config_hash()
    assert by["tr_is"]["config_hash"] != by["tr_frac"]["config_hash"]
    assert by["tr_is"]["config_hash"] == again[0]["config_hash"] == \
        tr_config_hash("chain_trust_region", vcfg, params["tr_is"])


def test_evaluate_dataset_writes_jsonl_and_warms_the_first_instance_only(tmp_path):
    import pytest
    torch = pytest.importorskip("torch")
    from cgmde.search.trust_region import TrustRegionParams

    root, names = _dataset(tmp_path)
    model, cfg = _tiny()
    out = str(tmp_path / "rows.jsonl")
    n_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        evaluate_dataset(root, "sc", "test", ["tr"], [0.5], [0], out=out, model=model, cfg=cfg,
                         variants={"tr": ("chain_trust_region", cfg, ["tr.preset=CA"])},
                         arm_params={"tr": TrustRegionParams(preset="CA")}, warm_forward=True,
                         log=lambda *a: None)
    finally:
        torch.set_num_threads(n_threads)
    rows = [json.loads(line) for line in open(out)]
    assert len(rows) == 2 and all(r["status"] != "error" for r in rows)
    assert [r["instance"] for r in rows] == names
    assert all(r["realised"]["fair_warm_forward"] is True for r in rows)
    assert rows[0]["realised"]["warm_forward_s"] > 0
    assert "warm_forward_s" not in rows[1]["realised"]
    assert {r["config_hash"][:6] for r in rows} == {"tr-v1-"}


def test_charge_init_shifts_the_chain_timestamps_with_the_trace_and_records_the_regime():
    """Under charge_init the arm's chain_t_first moves with its trace (it is a point on the arm
    clock), and fair_regime names the switches that applied."""
    import pytest
    torch = pytest.importorskip("torch")
    from cgmde.eval.run import fair_regime
    from cgmde.search.trust_region import TrustRegionParams

    inst = ES.sample("setcover", 25, "default", n_rows=20, n_cols=40, density=0.15)
    model, cfg = _tiny()
    params = {"chain_trust_region": TrustRegionParams(preset="CA")}
    n_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        rows = evaluate_instance(inst, "sc", ["chain_trust_region"], [1.0], [0], model=model, cfg=cfg,
                                 arm_params=params, warm_forward=True, charge_init=True, log=lambda *a: None)
        off = evaluate_instance(inst, "sc", ["chain_trust_region"], [1.0], [0], model=model, cfg=cfg,
                                arm_params=params, log=lambda *a: None)
    finally:
        torch.set_num_threads(n_threads)
    r = rows[0]
    assert r["status"] != "error", r["error"]
    rr = r["realised"]
    assert rr["chain_best_obj"] is not None
    assert rr["chain_t_first"] == pytest.approx(r["t_first"]) == pytest.approx(r["trace"][0][0])
    assert rr["chain_t_first"] >= rr["charged_init_s"] > 0
    init = r["timers"]["t_init_shared"]
    assert rr["charged_init_s"] == init and r["wall"] >= init
    o = off[0]
    assert o["realised"]["chain_t_first"] == pytest.approx(o["t_first"])
    assert "fair_regime" not in o["realised"] and "charged_init_s" not in o["realised"]
    assert rr["fair_regime"] == "charge_init+warm_forward"
    assert fair_regime({"arm": "chain_trust_region", "realised": {}}, False) == ""


def test_an_arm_that_fails_on_every_row_is_not_reported_as_a_successful_run(tmp_path, monkeypatch):
    """A systematically broken arm must fail the shard. An exit 0 with every row marked 'error' would hide it.

    The per-arm handler in `evaluate_instance` keeps one bad instance from killing a long run, so a
    wrong signature or a missing checkpoint would otherwise look like a healthy run.
    """
    import pytest
    pytest.importorskip("torch")
    from cgmde.eval import run as run_mod
    from cgmde.search.trust_region import TrustRegionParams

    root, _ = _dataset(tmp_path)
    model, cfg = _tiny()

    def boom(*a, **k):
        raise RuntimeError("simulated systematic failure")

    monkeypatch.setattr(run_mod, "_chain_trust_region", boom)
    out = tmp_path / "rows.jsonl"
    with pytest.raises(RuntimeError, match="failed on every single row"):
        run_mod.evaluate_dataset(root, "sc", "test", ["chain_trust_region"], [0.5], [0], out=str(out),
                                 model=model, cfg=cfg,
                                 arm_params={"chain_trust_region": TrustRegionParams(preset="CA")},
                                 log=lambda *a: None)
    rows = [json.loads(x) for x in out.read_text().splitlines()]
    assert rows and all(r["status"] == "error" for r in rows)
    assert all("simulated systematic failure" in r["error"] for r in rows)
