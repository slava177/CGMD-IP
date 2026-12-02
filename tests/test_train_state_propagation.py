"""Propagated training states with dual fixing: ModelConfig.train_state_dual_fixing and
train_state_implied_visible, the label-conflict handling of `cgmde.features.build_graph_dict`, and the
process-parallel graph builder (`cgmde.train.data_loader.ProcessBatchPrefetcher`).

The tests use hand-made instances and the tiny training fixture of tests/test_train.py.
"""
from __future__ import annotations

import dataclasses
import json
import os
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from cgmde.config import ExperimentConfig, apply_overrides, reference_config  # noqa: E402
from cgmde.features import FeatureConfig, build_graph_dict, build_static  # noqa: E402
from cgmde.instance import Instance  # noqa: E402
from cgmde.model.batch import GraphBatch  # noqa: E402
from cgmde.model.denoiser import Denoiser, DenoiserConfig  # noqa: E402
from cgmde.propagate import Propagator  # noqa: E402
from cgmde.state import PartialState  # noqa: E402
from cgmde.train.data_loader import InstanceStore, ProcessBatchPrefetcher, TrainSampler  # noqa: E402
from cgmde.train.train import load_checkpoint, make_model, save_checkpoint, train  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
CPU = torch.device("cpu")

PROP = FeatureConfig(propagate_training_states=True)
PROP_VIS = FeatureConfig(propagate_training_states=True, train_state_implied_visible=True)
DF = FeatureConfig(propagate_training_states=True, train_state_dual_fixing=True)
DF_VIS = FeatureConfig(propagate_training_states=True, train_state_dual_fixing=True,
                       train_state_implied_visible=True)
DF_OVERRIDES = ["model.propagate_training_states=true", "model.train_state_dual_fixing=true",
                "model.train_state_implied_visible=true"]


def chain_cover() -> Instance:
    """Set cover x0+x1 >= 1, x1+x2 >= 1, x2+x3 >= 1, x3+x4 >= 1 over five unit-cost binaries."""
    return Instance.from_rows("chain_cover", [({0: 1.0, 1: 1.0}, ">=", 1.0), ({1: 1.0, 2: 1.0}, ">=", 1.0),
                                              ({2: 1.0, 3: 1.0}, ">=", 1.0), ({3: 1.0, 4: 1.0}, ">=", 1.0)],
                              c=[1.0, 1.0, 1.0, 1.0, 1.0])


def _graph(inst, x, mask, cfg, k=None):
    st = build_static(inst, cfg)
    T = st.n_tokens
    lw = np.where(mask, 1.0 / T, 0.0)
    return st, build_graph_dict(st, tok_mask=np.asarray(mask, dtype=bool), x_visible=np.asarray(x, dtype=float),
                                loss_weight=lw, cfg=cfg)


def _finite_masked_nll(graphs: list[dict]) -> float:
    gb = GraphBatch.collate(graphs, CPU)
    dcfg = DenoiserConfig(F_var=gb.F_var, F_con=gb.F_con, F_edge=gb.F_edge, F_cand=gb.F_cand,
                          F_global=gb.F_global, hidden=8, layers=1, head_hidden=8)
    model = Denoiser(dcfg, init_seed=0)
    with torch.no_grad():
        loss = Denoiser.masked_nll(model.log_probs(gb), gb)      # raises on an inadmissible target
    assert torch.isfinite(loss)
    return float(loss)


# ---------------------------------------------------------------------------
# configuration: hash neutrality, validation, checkpoints
# ---------------------------------------------------------------------------
def test_the_fields_are_hash_neutral_at_their_default():
    base = reference_config()
    assert base.model.train_state_dual_fixing is False and base.model.train_state_implied_visible is False
    hd = base.hash_dict()["model"]
    assert "train_state_dual_fixing" not in hd and "train_state_implied_visible" not in hd
    # every non-default value is hashed and distinct
    hashes = {base.config_hash()}
    for over in (DF_OVERRIDES[:1], DF_OVERRIDES[:2], [DF_OVERRIDES[0], DF_OVERRIDES[2]], DF_OVERRIDES):
        c = apply_overrides(base, over)
        c.validate()
        hashes.add(c.config_hash())
    assert len(hashes) == 5
    fc = apply_overrides(base, DF_OVERRIDES).model.feature_config()
    assert fc == DF_VIS
    assert base.model.feature_config() == FeatureConfig()


def test_new_fields_need_propagate_training_states():
    base = reference_config()
    for over in (["model.train_state_dual_fixing=true"], ["model.train_state_implied_visible=true"]):
        with pytest.raises(AssertionError, match="propagate_training_states"):
            apply_overrides(base, over).validate()
    with pytest.raises(ValueError, match="propagate_training_states"):
        FeatureConfig(train_state_dual_fixing=True)
    with pytest.raises(ValueError, match="propagate_training_states"):
        FeatureConfig(train_state_implied_visible=True)


def test_checkpoints_without_and_with_the_fields_load(tmp_path):
    base = reference_config()
    base.model = base.model.replace(hidden=8, layers=1, head_hidden=8)
    on = apply_overrides(base, DF_OVERRIDES)
    for name, cfg in (("off.pt", base), ("on.pt", on)):
        feat = cfg.model.feature_config()
        save_checkpoint(tmp_path / name, make_model(cfg, feat, 0), cfg, feat, 1, 0, 0.0, 0.0, None)
        _, back, fc, meta = load_checkpoint(tmp_path / name, CPU)
        assert back == cfg and fc == feat and meta["config_hash"] == cfg.config_hash()
    # a checkpoint without the fields (neither in the experiment nor in the feature config)
    payload = torch.load(tmp_path / "off.pt", weights_only=True)
    for key in ("train_state_dual_fixing", "train_state_implied_visible"):
        del payload["experiment_config"]["model"][key]
        del payload["feature_config"][key]
    torch.save(payload, tmp_path / "old.pt")
    _, back, fc, meta = load_checkpoint(tmp_path / "old.pt", CPU)
    assert back.config_hash() == base.config_hash() == meta["config_hash"] and fc == FeatureConfig()


# ---------------------------------------------------------------------------
# label conflicts (hand-made set cover)
# ---------------------------------------------------------------------------
def test_dual_fixing_conflict_gets_the_x_star_target_and_a_finite_loss():
    inst = chain_cover()
    x = np.ones(5)                       # feasible, but x1 and x3 are redundant given x0, x2, x4
    mask = np.array([False, True, False, True, False])
    # sound propagation: nothing is implied, the label stays the target
    _, g = _graph(inst, x, mask, PROP)
    assert np.array_equal(g["target"], [1, 1, 1, 1, 1])
    assert np.array_equal(g["tok_masked"], mask)
    # dual fixing: x1 and x3 cover nothing new -> fixed to 0 (conflicts with the label's 1)
    for cfg in (DF, DF_VIS):
        st, g = _graph(inst, x, mask, cfg)
        assert np.array_equal(g["target"], [1, 0, 1, 0, 1]), "effective label x* = label with the fixings"
        x_star = np.array([1.0, 0.0, 1.0, 0.0, 1.0])
        ok, info = inst.verify(x_star)
        assert ok and info["objective"] <= float(inst.c @ x)
        adm = g["cand_admissible"]
        assert adm[st.tok_offsets[:-1] + g["target"]].all(), "every target is admissible"
    _, g_df = _graph(inst, x, mask, DF)
    assert np.array_equal(g_df["tok_masked"], mask), "without implied_visible the fixed tokens stay masked"
    _, g_vis = _graph(inst, x, mask, DF_VIS)
    assert not g_vis["tok_masked"].any(), "implied_visible: the dual-fixed tokens are implications"
    assert np.all(g_vis["loss_weight"] == 0)
    # the loss is exactly 0 in both representations here (every masked token is fixed)
    assert _finite_masked_nll([g_df]) == 0.0


def test_conflict_handling_does_not_modify_the_callers_arrays():
    inst = chain_cover()
    st = build_static(inst, DF)
    x = np.ones(5)
    tgt = np.ones(5, dtype=np.int64)
    mask = np.array([False, True, False, True, False])
    lw = np.where(mask, 0.2, 0.0)
    g = build_graph_dict(st, tok_mask=mask, x_visible=x, target=tgt, loss_weight=lw, cfg=DF_VIS)
    assert np.array_equal(tgt, np.ones(5)) and np.array_equal(x, np.ones(5))
    assert np.array_equal(mask, [False, True, False, True, False]) and np.array_equal(lw, [0, 0.2, 0, 0.2, 0])
    assert np.array_equal(g["target"], [1, 0, 1, 0, 1])


def test_sound_propagation_contradicting_the_label_raises():
    inst = chain_cover()
    bad = np.array([0.0, 0.0, 1.0, 1.0, 1.0])     # infeasible: row x0 + x1 >= 1 uncovered
    mask = np.array([False, True, False, False, False])
    for cfg in (PROP, PROP_VIS, DF, DF_VIS):       # visible x0 = 0 forces x1 = 1 (a row implication)
        with pytest.raises(ValueError, match="sound implication"):
            _graph(inst, bad, mask, cfg)
    with pytest.raises(ValueError, match="pruned"):   # the visible part itself contradicts a row
        _graph(inst, bad, np.zeros(5, dtype=bool), DF)


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_implied_visible_training_state_equals_the_controllers_state(seed):
    """prop(+DF)+implied_visible builds exactly the graph the controller builds from its PartialState."""
    from cgmde.generators import ecole_gen as ecole
    inst = ecole.sample("setcover", 5 + seed, n_rows=30, n_cols=60, density=0.1)
    x = np.ones(inst.n)
    rng = np.random.default_rng(seed)
    for dual, cfg in ((False, PROP_VIS), (True, DF_VIS)):
        st = build_static(inst, cfg)
        for p_mask in (0.1, 0.3, 0.6):
            mask = rng.random(st.n_tokens) < p_mask
            g = build_graph_dict(st, tok_mask=mask, x_visible=x, cfg=cfg)
            state = PartialState(inst, st.tokens)
            for t in np.flatnonzero(~mask):
                state.fix(int(t), 1, True, {"decision": int(t)})
            Propagator(inst, dual_fixing=dual).propagate(state)
            g_inf = build_graph_dict(st, state)
            for key in g_inf:
                assert np.array_equal(g[key], g_inf[key]), (dual, p_mask, key)
            if dual and p_mask == 0.1:
                assert (mask & ~g["tok_masked"]).any(), "the check is vacuous without implied tokens"


def test_legacy_propagation_representation_is_unchanged():
    """propagate_training_states alone keeps implied tokens masked (its behaviour before these fields).
    implied_visible changes only the masked / visible-value inputs of the implied tokens, never the loss."""
    from cgmde.features import var_feature_names
    inst = chain_cover()
    x = np.array([0.0, 1.0, 0.0, 1.0, 0.0])      # a minimal cover
    mask = np.array([False, True, False, False, False])   # visible x0 = x2 = 0 force x1 = 1 (sound)
    _, g = _graph(inst, x, mask, PROP)
    _, g_vis = _graph(inst, x, mask, PROP_VIS)
    assert np.array_equal(g["tok_masked"], mask) and not g_vis["tok_masked"].any()
    assert np.array_equal(g["cand_admissible"], [True, False, False, True, True, False, False, True, True, False])
    for key in ("cand_admissible", "con_feat", "target", "edge_feat"):
        assert np.array_equal(g[key], g_vis[key]), key
    names = var_feature_names(PROP)
    differ = np.flatnonzero((g["var_feat"] != g_vis["var_feat"]).any(axis=0))
    assert sorted(names[i] for i in differ) == ["is_masked", "visible_value"]
    assert _finite_masked_nll([g]) == 0.0      # the implied token's term is exactly 0 in both


# ---------------------------------------------------------------------------
# training loop: DF states on the fixture (its pools hold all-ones covers: many conflicts), workers
# ---------------------------------------------------------------------------
def _fixture():
    """tests/test_train.py as a module (its dataset builder, tiny config and CLI loader)."""
    import importlib.util
    import sys
    mod = sys.modules.get("test_train")
    if mod is None:
        spec = importlib.util.spec_from_file_location("test_train", ROOT / "tests" / "test_train.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def data(tmp_path_factory):
    tt = _fixture()
    root = tmp_path_factory.mktemp("cgmd_dfprop_data")
    info = tt._build_dataset(root)
    info["root"] = root
    return info


@pytest.fixture(scope="module", autouse=True)
def _one_thread():
    n = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(n)


def _tiny(**kw):
    cfg = _fixture().tiny_config(**kw)
    return cfg


def test_fixture_batches_contain_conflicts_and_train_with_finite_losses(data, tmp_path):
    tt = _fixture()
    cfg = apply_overrides(_tiny(steps=6, warmup_steps=1, val_every=6), DF_OVERRIDES)
    cfg.validate()
    feat = cfg.model.feature_config()
    base_feat = FeatureConfig()
    store = InstanceStore(data["root"], tt.FAMILIES, "train", feat, 0.2, 2.0)
    sampler = TrainSampler(store, cfg, feat, np.random.SeedSequence(0))
    n_conflict = n_implied = 0
    for _ in range(20):
        plan = sampler.plan_batch()
        for rec, m, mask, lw in zip(plan.records, plan.members, plan.masks, plan.loss_weights):
            g = sampler.build_example(rec, int(m), mask, lw)
            n_conflict += int((g["target"] != rec.targets[int(m)]).sum())
            n_implied += int((mask & ~g["tok_masked"]).sum())
            g0 = build_graph_dict(rec.static, None, tok_mask=mask, x_visible=rec.solution(int(m)),
                                  target=rec.targets[int(m)], loss_weight=lw, cfg=base_feat)
            assert np.array_equal(g0["target"], rec.targets[int(m)])
    assert n_conflict > 0 and n_implied > 0
    res = train(cfg, data["root"], tt.FAMILIES, tmp_path / "df", prefetch=0, log_every=1000)
    assert res.steps_done == 6 and all(np.isfinite(res.losses))
    assert res.log_records[-1]["n_skipped"] == 0


@pytest.mark.parametrize("overrides", [[], DF_OVERRIDES], ids=["default", "prop_df_vis"])
def test_worker_processes_give_the_same_batches_and_losses(data, tmp_path, overrides):
    tt = _fixture()
    cfg = apply_overrides(_tiny(steps=6, warmup_steps=1, val_every=6), overrides)
    feat = cfg.model.feature_config()
    seq = TrainSampler(InstanceStore(data["root"], tt.FAMILIES, "train", feat, 0.2, 2.0), cfg, feat,
                       np.random.SeedSequence(4))
    par = TrainSampler(InstanceStore(data["root"], tt.FAMILIES, "train", feat, 0.2, 2.0), cfg, feat,
                       np.random.SeedSequence(4))
    with ProcessBatchPrefetcher(par, workers=2, depth=2) as it:
        for _ in range(8):
            a, b = seq.next_batch(), it.next()
            for f in ("instance_ids", "member_ids", "levels", "n_tok", "n_masked"):
                assert np.array_equal(getattr(a, f), getattr(b, f)), f
            assert a.nnz == b.nnz and len(a.graphs) == len(b.graphs)
            for ga, gb in zip(a.graphs, b.graphs):
                assert list(ga) == list(gb)
                for key in ga:
                    va, vb = np.asarray(ga[key]), np.asarray(gb[key])
                    assert va.dtype == vb.dtype and np.array_equal(va, vb), key
    r0 = train(cfg, data["root"], tt.FAMILIES, tmp_path / "w0", prefetch=0, log_every=1000)
    r2 = train(cfg, data["root"], tt.FAMILIES, tmp_path / "w2", prefetch=2, log_every=1000, workers=2)
    assert r0.losses == r2.losses, "worker processes must not change the batch sequence"
    meta = json.loads((tmp_path / "w2" / "run_meta.json").read_text())
    assert meta["workers"] == 2 and "workers" not in json.loads((tmp_path / "w0" / "run_meta.json").read_text())


def test_worker_exceptions_reach_the_consumer(data, monkeypatch):
    tt = _fixture()
    cfg = _tiny()
    feat = cfg.model.feature_config()
    sampler = TrainSampler(InstanceStore(data["root"], tt.FAMILIES, "train", feat, 0.2, 2.0), cfg, feat,
                           np.random.SeedSequence(0))
    from cgmde.train import data_loader as dl

    def boom(*a, **k):
        raise RuntimeError("boom in a worker")
    monkeypatch.setattr(dl, "_build_graph", boom)          # inherited by the forked workers
    with ProcessBatchPrefetcher(sampler, workers=1, depth=1) as it:
        with pytest.raises(RuntimeError, match="boom in a worker"):
            it.next()


def _slow_build(*a, **k):
    import time as _t
    _t.sleep(60)                                            # long enough to be killed mid-build


def test_a_killed_worker_raises_instead_of_hanging(data, monkeypatch):
    import os
    import signal
    import time as _t
    tt = _fixture()
    cfg = _tiny()
    feat = cfg.model.feature_config()
    sampler = TrainSampler(InstanceStore(data["root"], tt.FAMILIES, "train", feat, 0.2, 2.0), cfg, feat,
                           np.random.SeedSequence(0))
    from cgmde.train import data_loader as dl
    monkeypatch.setattr(dl, "_build_graph", _slow_build)    # inherited by the forked workers
    with ProcessBatchPrefetcher(sampler, workers=1, depth=1) as it:
        _t.sleep(1.0)                                       # let the worker start a build
        os.kill(next(iter(it._pids)), signal.SIGKILL)
        t0 = _t.monotonic()
        with pytest.raises(RuntimeError, match="worker process died"):
            it.next()
        assert _t.monotonic() - t0 < 30


def test_a_stalled_batch_times_out(data, monkeypatch):
    tt = _fixture()
    cfg = _tiny()
    feat = cfg.model.feature_config()
    sampler = TrainSampler(InstanceStore(data["root"], tt.FAMILIES, "train", feat, 0.2, 2.0), cfg, feat,
                           np.random.SeedSequence(0))
    from cgmde.train import data_loader as dl
    monkeypatch.setattr(dl, "_build_graph", _slow_build)
    with ProcessBatchPrefetcher(sampler, workers=1, depth=1, stall_timeout=2.0) as it:
        with pytest.raises(TimeoutError, match="not built within"):
            it.next()


def test_a_contradicted_training_state_falls_back_instead_of_aborting(data, monkeypatch):
    tt = _fixture()
    cfg = _tiny()
    feat = dataclasses.replace(cfg.model.feature_config(), propagate_training_states=True,
                               train_state_dual_fixing=True, train_state_implied_visible=True)
    store = InstanceStore(data["root"], tt.FAMILIES, "train", feat, 0.2, 2.0)
    rec = store.get(int(store.alive_indices()[0]))
    T = rec.static.n_tokens
    mask, lw = np.ones(T, dtype=bool), np.full(T, 0.5)
    from cgmde.train import data_loader as dl
    real = dl.build_graph_dict

    def fake(static, state, cfg=None, **kw):
        if cfg.propagate_training_states:
            raise ValueError("propagation ruled out the clean value of masked token(s) [0] by a sound implication")
        return real(static, state, cfg=cfg, **kw)
    monkeypatch.setattr(dl, "build_graph_dict", fake)
    monkeypatch.setattr(dl, "_PROPAGATION_FALLBACKS", 0)
    plain = dataclasses.replace(feat, propagate_training_states=False, train_state_dual_fixing=False,
                                train_state_implied_visible=False)
    with pytest.warns(RuntimeWarning, match="built without propagation"):
        g = dl._build_graph(rec, 0, mask, lw, feat)
    ref = real(rec.static, None, tok_mask=mask, x_visible=rec.solution(0), target=rec.targets[0], loss_weight=lw,
               cfg=plain)
    assert set(g) == set(ref) and all(np.array_equal(g[k], ref[k]) for k in ref)
    monkeypatch.setattr(dl, "_MAX_PROPAGATION_FALLBACKS", 1)
    with pytest.raises(RuntimeError, match="systematic"):
        dl._build_graph(rec, 0, mask, lw, feat)


def test_cli_set_overrides_reach_the_config(tmp_path):
    import argparse
    cli = _fixture()._cli_module()
    base = reference_config()
    ns = argparse.Namespace(device=None, seed=3, steps=None, val_every=None, set=DF_OVERRIDES)
    new, over = cli.apply_overrides(base, ns)
    assert over == {"model.propagate_training_states": True, "model.train_state_dual_fixing": True,
                    "model.train_state_implied_visible": True, "seed": 3}
    assert new.model.feature_config() == DF_VIS and new.train.seed == 3
    assert new.config_hash() == apply_overrides(base, DF_OVERRIDES + ["train.seed=3"]).config_hash()
    with pytest.raises(ValueError):
        cli.apply_overrides(base, argparse.Namespace(device=None, seed=None, steps=None, val_every=None,
                                                     set=["model.no_such_field=1"]))
    with pytest.raises(AssertionError, match="propagate_training_states"):
        cli.apply_overrides(base, argparse.Namespace(device=None, seed=None, steps=None, val_every=None,
                                                     set=["model.train_state_dual_fixing=true"]))


def test_cli_trains_with_set_and_workers(data, tmp_path):
    """The training command line: --set of the three fields plus --workers, end to end on the fixture."""
    import subprocess
    import sys
    tt = _fixture()
    cfg = _tiny(steps=4, warmup_steps=1, val_every=4)
    cfg_path = tmp_path / "cfg.yaml"
    cfg.save_yaml(str(cfg_path))
    out = tmp_path / "cli_df"
    cmd = [sys.executable, str(ROOT / "scripts" / "train.py"), "--config", str(cfg_path), "--data", str(data["root"]),
           "--families", *tt.FAMILIES, "--out", str(out), "--device", "cpu", "--seed", "0", "--threads", "1",
           "--quiet", *[a for s in DF_OVERRIDES for a in ("--set", s)], "--workers", "2"]
    env = dict(os.environ, PYTHONPATH=str(ROOT))
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=300, cwd=str(ROOT), env=env)
    assert proc.returncode == 0, f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
    summary = json.loads(proc.stdout.strip().splitlines()[-1])
    expected = apply_overrides(cfg, DF_OVERRIDES)
    assert summary["config_hash"] == expected.config_hash() != cfg.config_hash()
    _, ckpt_cfg, fc, _ = load_checkpoint(out / "last.pt", CPU)
    assert fc == DF_VIS and ckpt_cfg.model.train_state_dual_fixing and ckpt_cfg.model.train_state_implied_visible
    assert json.loads((out / "run_meta.json").read_text())["workers"] == 2
