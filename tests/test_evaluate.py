"""scripts/evaluate.py: CGMD-IP + TR through the command line.

Every dataset here is a synthetic one written into ``tmp_path``.
"""
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

from cgmde.config import apply_overrides
from cgmde.data.dataset import update_manifest, write_instance
from cgmde.data.pool import SolutionPool
from cgmde.eval.run import sampling_config, tr_config_hash
from cgmde.generators import ecole_gen as ES
from cgmde.search.trust_region import TrustRegionParams

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "evaluate.py"
FROZEN = ["controller.lp_witness_min_fixed_frac=1.0", "controller.proposal.n_levels=4"]


def _evaluate_module():
    spec = importlib.util.spec_from_file_location("cgmde_scripts_evaluate_t", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


EV = _evaluate_module()


def _tiny(hidden=32):
    from cgmde.config import solver_free_config
    from cgmde.features import FeatureConfig, feature_widths
    from cgmde.model.denoiser import Denoiser, DenoiserConfig
    cfg = solver_free_config()
    cfg = cfg.replace(model=cfg.model.replace(hidden=hidden, layers=2, head_hidden=hidden))
    w = feature_widths(FeatureConfig())
    model = Denoiser(DenoiserConfig(F_var=w["F_var"], F_con=w["F_con"], F_edge=w["F_edge"], F_cand=w["F_cand"],
                                    F_global=w["F_global"], hidden=hidden, layers=2, head_hidden=hidden),
                     init_seed=0).eval()
    return model, cfg


def _tiny_ckpt(path):
    """A loadable checkpoint of the tiny network (`cgmde.train.train.save_checkpoint`)."""
    from cgmde.train.train import save_checkpoint
    model, cfg = _tiny()
    save_checkpoint(path, model, cfg, cfg.model.feature_config(), 1, 0, 0.0, 0.0, None)
    return path


def _dataset(tmp_path, seeds=(41, 42), split="val", family="sc"):
    root = str(tmp_path / "ds")
    names = []
    for s in seeds:
        inst = ES.sample("setcover", s, "default", n_rows=12, n_cols=24, density=0.25)
        x = np.ones(inst.n)
        ok, info = inst.verify(x)
        assert ok
        pool = SolutionPool(X=x[None, :].astype(np.int8), objs=np.array([info["objective"]]), source=["given"],
                            ref_status="feasible", ref_obj=info["objective"], dual_bound=-np.inf, effort_s=0.0, meta={})
        write_instance(root, family, split, inst, pool)
        names.append(inst.name)
    update_manifest(root, family, split=split, names=names)
    return root, names


def _rows(path):
    return [json.loads(x) for x in Path(path).read_text().splitlines()]


def _cli(*argv, cwd=None):
    return subprocess.run([sys.executable, str(SCRIPT), *argv], capture_output=True, text=True, cwd=cwd or ROOT)


# --------------------------------------------------------------------------- variants and arguments
def test_bad_variants_are_refused_before_any_work(tmp_path):
    def run(*extra):
        return _cli("--data", str(tmp_path), "--family", "x", "--split", "val", "--ckpt", "x.pt",
                    "--out", str(tmp_path / "o"), *extra)
    for extra, msg in [
        (("--variant", "v", "no_such_arm"), "base arm must be one of chain_trust_region"),
        (("--variant", "chain_trust_region", "chain_trust_region", "tr.preset=IS"), "name is a base arm"),
        (("--variant", "v", "chain_trust_region", "tr.preset=IS", "--variant", "v", "chain_trust_region",
          "tr.preset=CA"), "name already used"),
        (("--variant", "v", "chain_trust_region", "model.hidden=8", "tr.preset=IS"), "must start with controller."),
        (("--variant", "v", "chain_trust_region", "outer.restart_every=0", "tr.preset=IS"), "must start with"),
        (("--variant", "v", "chain_trust_region"), "needs a region"),
        (("--variant", "v", "chain_trust_region", "tr.preset=IS", "tr.k0=3"), "tr.preset excludes"),
        (("--variant", "v", "chain_trust_region", "tr.preset=IS", "--shard", "2", "--n-shards", "2"),
         "--shard must lie in"),
        (("--variant", "v", "chain_trust_region", "tr.preset=IS", "--first-instance", "-1"),
         "--first-instance must be >= 0"),
    ]:
        p = run(*extra)
        assert p.returncode != 0 and msg in p.stderr, (extra, p.stderr[-400:])
        assert not (tmp_path / "o_shard0.jsonl").exists()


def test_check_and_build_variants_record_the_overrides_and_the_hash():
    _, cfg = _tiny()
    specs, params = EV.check_variants([["a", "chain_trust_region", *FROZEN, "tr.preset=IS"],
                                       ["b", "chain_trust_region", *FROZEN, "tr.units=frac", "tr.k0=0.5",
                                        "tr.k1=0.01", "tr.delta=0", "tr.emphasis=default"]])
    assert [s[0] for s in specs] == ["a", "b"] and specs[0][2] == FROZEN
    assert params["a"] == TrustRegionParams(preset="IS")
    assert params["b"] == TrustRegionParams(units="frac", k0=0.5, k1=0.01, delta=0.0, emphasis="default")
    variants, msgs = EV.build_variants(specs, cfg, params)
    vcfg = apply_overrides(cfg, FROZEN)
    assert variants["a"][0] == "chain_trust_region" and variants["a"][2] == FROZEN + ["tr.preset=IS"]
    assert variants["a"][1].config_hash() == vcfg.config_hash()
    assert tr_config_hash("chain_trust_region", vcfg, params["a"]) in msgs[0]
    assert tr_config_hash("chain_trust_region", vcfg, params["a"]) != tr_config_hash("chain_trust_region", vcfg,
                                                                                         params["b"])
    # the row hash covers the sampling configuration (`sampling_config`) and every parameter
    assert tr_config_hash("chain_trust_region", vcfg, params["a"]) == tr_config_hash(
        "chain_trust_region", sampling_config(vcfg), params["a"])


def test_the_test_split_needs_allow_test(tmp_path):
    root, names = _dataset(tmp_path, seeds=(81,), split="test")
    ck = _tiny_ckpt(tmp_path / "tiny.pt")
    base = ["--data", root, "--family", "sc", "--ckpt", str(ck), "--budgets", "1", "--seeds", "0", "--device", "cpu",
            "--variant", "tr", "chain_trust_region", *FROZEN, "tr.preset=CA"]
    out = tmp_path / "o"
    for extra in ([], ["--split", "test"]):                 # the default split is test
        p = _cli(*base, *extra, "--out", str(out))
        assert p.returncode == 2 and "--allow-test" in p.stderr, p.stderr[-400:]
    for extra in (["--split", "./test"], ["--split", "sc/test"], ["--split", ".."]):
        p = _cli(*base, *extra, "--allow-test", "--out", str(out))
        assert p.returncode == 2 and "got a path" in p.stderr, (extra, p.stderr[-300:])
    assert not Path(str(out) + "_shard0.jsonl").exists()
    assert EV.split_guard_error("val", ["sc"], False) is None
    assert EV.split_guard_error("test", ["sc"], True) is None
    assert "--allow-test" in EV.split_guard_error("test", ["sc"], False)


def test_the_cli_runs_the_arm_with_a_real_checkpoint_from_another_directory(tmp_path):
    """--ckpt loads a cgmde.train checkpoint. The script puts its checkout first on sys.path itself."""
    root, names = _dataset(tmp_path, seeds=(97, 98))
    ck = _tiny_ckpt(tmp_path / "tiny.pt")
    p = _cli("--data", root, "--family", "sc", "--split", "val", "--ckpt", str(ck),
             "--variant", "tr", "chain_trust_region", *FROZEN, "tr.emphasis=default", "tr.units=frac", "tr.k0=0.5",
             "tr.k1=0.01", "tr.delta=0",
             "--budgets", "2", "--seeds", "0", "--train-seed", "0", "--device", "cpu",
             "--warm-forward", "--charge-init", "--out", str(tmp_path / "o"), cwd=str(tmp_path))
    assert p.returncode == 0, p.stderr[-1500:]
    rows = _rows(tmp_path / "o_shard0.jsonl")
    assert [r["instance"] for r in rows] == names
    for r in rows:
        assert r["status"] != "error", r["error"]
        assert r["arm"] == "tr" and r["base_arm"] == "chain_trust_region"
        assert r["config_hash"].startswith("tr-v1-") and r["overrides"][:2] == FROZEN
        rr = r["realised"]
        assert rr["tr_emphasis"] == "default" and rr["tr_marginals"] == "denoiser"
        assert rr["fair_regime"] == "charge_init+warm_forward"
    assert rows[0]["config_hash"] == rows[1]["config_hash"]
