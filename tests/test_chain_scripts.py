"""The K-sample scripts: `paired_chains.py` and `sample_chains.py` (--save-vectors and its sidecar
`cgmde/eval/vectors.py`).

The scripts are imported as modules (they live outside the package). The rows of the
analysis tests are written by hand, so every expected number can be checked with a pocket
calculator. The end-to-end tests use tiny instances and an untrained checkpoint on the CPU.
"""
from __future__ import annotations

import importlib.util
import json
import math
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]


def _script(name: str):
    spec = importlib.util.spec_from_file_location(f"cgmd_scripts_{name}", ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _row(inst: str, variant: str, objs: list, *, ref: float = 10.0, family: str = "fam",
         ckpt: str = "runs/fam_s0/best.pt", h: str = "h1", seed: int = 0) -> dict:
    return {"family": family, "ckpt": ckpt, "instance": inst, "variant": variant, "config_hash": h,
            "seed": seed, "reference": {"ref_obj": ref},
            "samples": {"k": len(objs), "objectives": objs, "seconds_per_sample": 1.0, "config_hash": h}}


def _write(path: Path, rows: list[dict]) -> str:
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return str(path)


# ---------------------------------------------------------------------------
# paired_chains.py
# ---------------------------------------------------------------------------
def test_paired_chains_numbers_on_hand_made_rows(tmp_path):
    pc = _script("paired_chains")
    rows = [
        _row("i0", "a", [12.0, 14.0]), _row("i0", "b", [11.0, 11.0]),      # a: 3/13, b: 1/11 -> B wins
        _row("i1", "a", [20.0, None]), _row("i1", "b", [20.0, None]),      # identical vectors -> tie
        _row("i2", "a", [10.0, 10.0]), _row("i2", "b", [None, None]),      # B infeasible: left out
    ]
    f1 = _write(tmp_path / "x_shard0.jsonl", rows)
    _write(tmp_path / "x_shard1.jsonl", [rows[0]])                       # a duplicate row
    groups, info = pc.load_groups([str(tmp_path / "x_shard*.jsonl")])
    assert info["rows"] == 7 and info["duplicates"] == 1 and f1
    fg = groups["fam"]
    ka, kb = pc.match("best.pt:a", fg), pc.match("fam_s0/best.pt:b", fg)
    p = pc.paired(fg[ka], fg[kb], n_boot=200, rng=np.random.default_rng(0))
    d0, d1 = 1 / 11 - 3 / 13, 0.0
    assert p["n"] == 2 and p["n_common"] == 3
    assert math.isclose(p["mean"], (d0 + d1) / 2)
    assert math.isclose(p["se"], float(np.std([d0, d1], ddof=1) / math.sqrt(2)))
    assert (p["w"], p["t"], p["l"]) == (1, 1, 0)
    # aggregate: A = |mean(12,14,20,10,10) - 10| / 13.2. B = |mean(11,11,20) - 10| / 14
    assert math.isclose(p["agg_a"], 3.2 / 13.2) and math.isclose(p["agg_b"], 4.0 / 14.0)
    assert math.isclose(p["agg_diff"], 4.0 / 14.0 - 3.2 / 13.2)
    assert p["agg_diff_boot_se"] > 0
    assert p["identical"] == 1
    st = pc.group_stats(fg[ka])
    assert st["n_inst"] == 3 and math.isclose(st["feasible"], (1 + 0.5 + 1) / 3)


def test_paired_chains_splits_hashes_pools_seeds_and_rejects_ambiguity(tmp_path):
    pc = _script("paired_chains")
    rows = [_row("i0", "a", [12.0], h="old"), _row("i0", "a", [14.0], h="new"),
            _row("i0", "b", [11.0], h="new", seed=0), _row("i0", "b", [13.0], h="new", seed=1)]
    groups, _ = pc.load_groups([_write(tmp_path / "r.jsonl", rows)])
    fg = groups["fam"]
    assert len(fg) == 3, "one group per config hash"
    with pytest.raises(ValueError, match="ambiguous"):
        pc.match("best.pt:a", fg)
    kb = pc.match("best.pt:b", fg)
    assert fg[kb]["i0"]["objs"] == [11.0, 13.0], "decode seeds of one instance are pooled in seed order"
    assert pc.match("best.pt:a@ol", fg)[2] == "old" and pc.match("other.pt:a@old", fg) is None
    lab = pc.labels(fg)
    assert sorted(lab.values()) == ["fam_s0/best.pt:a@new", "fam_s0/best.pt:a@old", "fam_s0/best.pt:b"]
    text, js = pc.report(groups, "best.pt:a@new", "best.pt:b", None, n_boot=0, seed=0)
    assert js["fam"]["pairs"][0]["n"] == 1 and "fam_s0/best.pt:b" in text
    # --base mode: every other variant of the same checkpoint against the base
    text, js = pc.report({"fam": {k: v for k, v in fg.items() if k[2] == "new"}}, None, None, "a", 0, 0)
    assert [p["b"] for p in js["fam"]["pairs"]] == ["fam_s0/best.pt:b"]


def test_paired_chains_keeps_splits_and_budgets_apart_and_keeps_the_last_duplicate(tmp_path):
    pc = _script("paired_chains")
    both = [_row(f"fam_{sp}_{k}", "frozen", [11.0], ckpt="none", h="f-v1")
            for sp in ("val", "test") for k in range(2)]
    timed = [dict(_row("fam_test_0", "mix", [o], ckpt=None, h="t1"), budget_s=b, seed=None, decode_seed=0)
             for b, o in ((10.0, 13.0), (60.0, 12.0))]
    chain = [_row("fam_val_0", "conf", [12.0])]                       # one split, no budget: no suffix
    f0 = _write(tmp_path / "r_shard0.jsonl", both + timed + chain)
    _write(tmp_path / "r_shard1.jsonl", [_row("fam_val_0", "conf", [14.0])])   # a re-run: supersedes
    groups, info = pc.load_groups([str(tmp_path / "r_shard*.jsonl")])
    assert f0 and info["rows"] == 8 and info["duplicates"] == 1, "the 10 s and 60 s rows are not duplicates"
    fg = groups["fam"]
    assert sorted(k[1] for k in fg) == ["conf", "frozen[test]", "frozen[val]", "mix/10s", "mix/60s"]
    assert fg[pc.match("none:frozen[val]", fg)].keys() == {"fam_val_0", "fam_val_1"}
    assert fg[pc.match("-:mix/60s", fg)]["fam_test_0"]["objs"] == [12.0]
    assert fg[pc.match("best.pt:conf", fg)]["fam_val_0"]["objs"] == [14.0], "the last duplicate is kept"
    with pytest.raises(ValueError, match=r"ambiguous.*frozen\[test\]"):
        pc.match("none:frozen", fg)
    with pytest.raises(ValueError, match=r"--base 'mix' is ambiguous.*mix/10s"):
        pc.pairs_for(fg, None, None, "mix")                           # not a silently empty table
    assert [p[1][1] for p in pc.pairs_for(fg, None, None, "mix/10s")] == ["mix/60s"]
    assert sorted(pc.labels(fg).values()) == ["-:mix/10s", "-:mix/60s", "fam_s0/best.pt:conf",
                                              "none:frozen[test]", "none:frozen[val]"]
    assert pc._split({"instance": "x", "split": "train"}) == "train" and pc._split({"instance": "x"}) == "-"


def test_paired_chains_signed_gap_and_below_ref(tmp_path):
    pc = _script("paired_chains")
    rows = [_row("i0", "a", [8.0, 10.0]), _row("i0", "b", [12.0, 12.0]),     # a beats the reference 10
            _row("i1", "a", [10.0, 12.0]), _row("i1", "b", [9.0, 9.0])]
    groups, _ = pc.load_groups([_write(tmp_path / "r.jsonl", rows)])
    fg = groups["fam"]
    ka, kb = pc.match("best.pt:a", fg), pc.match("best.pt:b", fg)
    # per instance, signed: a = (9 - 10)/10, (11 - 10)/11 and b = (12 - 10)/12, (9 - 10)/10
    p = pc.paired(fg[ka], fg[kb], 0, np.random.default_rng(0), gap="signed")
    d0, d1 = 2 / 12 - (-1 / 10), -1 / 10 - 1 / 11
    assert math.isclose(p["mean"], (d0 + d1) / 2) and (p["w"], p["l"]) == (1, 1)
    # aggregate, signed: a = (10 - 10)/10 = 0 and b = (10.5 - 10)/10.5
    assert math.isclose(p["agg_a"], 0.0, abs_tol=1e-15) and math.isclose(p["agg_b"], 0.5 / 10.5)
    pa = pc.paired(fg[ka], fg[kb], 0, np.random.default_rng(0))
    assert math.isclose(pa["mean"], ((2 / 12 - 1 / 10) + (1 / 10 - 1 / 11)) / 2), "abs is the default"
    assert pc.signed_gap(9.0, 10.0) == -0.1 and pc.abs_gap(9.0, 10.0) == 0.1
    assert pc.signed_gap(-11.0, -10.0) == pytest.approx(-1 / 11), "minimisation form: lower is better"
    assert pc.group_stats(fg[ka])["n_below_ref"] == 1 and pc.group_stats(fg[kb])["n_below_ref"] == 1
    text, js = pc.report(groups, "best.pt:a", "best.pt:b", None, 0, 0, gap="signed")
    assert "signed gap" in text and "| 1/2 |" in text
    assert js["fam"]["groups"]["fam_s0/best.pt:a"]["agg_gap"] == pytest.approx(0.0, abs=1e-15)
    text_abs, _ = pc.report(groups, "best.pt:a", "best.pt:b", None, 0, 0)
    assert "abs gap (aggregate)" in text_abs and "signed" not in text_abs


# ---------------------------------------------------------------------------
# sample_chains.py
# ---------------------------------------------------------------------------
def test_sample_chains_instance_indices():
    sc = _script("sample_chains")
    assert sc.instance_indices(100) == list(range(100))
    assert sc.instance_indices(100, 0, 25) == list(range(25))
    assert sc.instance_indices(100, 0, 0) == list(range(100)), "--max-instances 0 means all"
    assert sc.instance_indices(100, 25, 50) == list(range(25, 75))
    assert sc.instance_indices(30, 25, 50) == list(range(25, 30)) and sc.instance_indices(20, 25) == []


# ---------------------------------------------------------------------------
# --save-vectors: the K-sample vector sidecar
# ---------------------------------------------------------------------------
def test_vector_sidecar_round_trip(tmp_path):
    from cgmde.eval.vectors import append_vectors, load_vectors, sidecar_path
    assert sidecar_path(tmp_path / "a_shard3.jsonl") == tmp_path / "a_shard3.vectors.npz"
    path = tmp_path / "a_shard0.vectors.npz"
    x0 = np.array([[0.0, 1.0, 1.0], [np.nan] * 3])
    x1 = np.array([[1.0, 0.0, 2.5]])
    assert append_vectors(path, 0, x0, {"family": "f", "instance": "i0", "variant": "v", "ckpt": "a/last.pt",
                                        "config_hash": "h", "seed": 0, "objectives": [2.0, None]}) == "x_0"
    append_vectors(path, 1, x1, {"family": "f", "instance": "i1", "variant": "v", "ckpt": "a/last.pt",
                                 "config_hash": "h", "seed": 0})
    with pytest.raises(ValueError):
        append_vectors(path, 1, x1, {})
    # same instance, variant, hash and seed from ANOTHER checkpoint (same recipe, other data)
    append_vectors(path, 2, x1, {"family": "f", "instance": "i1", "variant": "v", "ckpt": "b/last.pt",
                                 "config_hash": "h", "seed": 0})
    got = load_vectors(path)
    assert len(got) == 3
    X, meta = got[("f", "i0", "v", "a/last.pt", "h", 0)]
    assert np.array_equal(X, x0, equal_nan=True) and meta["objectives"] == [2.0, None]
    assert meta["k"] == 2 and meta["n"] == 3 and meta["line"] == 0
    assert np.array_equal(got[("f", "i1", "v", "a/last.pt", "h", 0)][0], x1)
    assert got[("f", "i1", "v", "b/last.pt", "h", 0)][1]["line"] == 2
    with np.load(path) as z:                                    # a plain .npz for anyone else
        assert sorted(z.files) == ["meta_0", "meta_1", "meta_2", "x_0", "x_1", "x_2"]
    append_vectors(path, 3, x1, {"family": "f", "instance": "i1", "variant": "v", "ckpt": "b/last.pt",
                                 "config_hash": "h", "seed": 0})
    with pytest.raises(ValueError, match="duplicate"):
        load_vectors(path)


def test_sample_chains_save_vectors_end_to_end(tmp_path, monkeypatch):
    """With --save-vectors the rows are unchanged apart from the `vectors` pointer, and every
    stored vector is the verified solution behind the row's objective (NaN rows for the rest)."""
    torch = pytest.importorskip("torch")
    from cgmde.config import reference_config
    from cgmde.data.dataset import update_manifest, write_instance
    from cgmde.eval.vectors import load_vectors
    from cgmde.generators import ecole_gen as ecole
    from cgmde.train.train import make_model, save_checkpoint

    root = tmp_path / "ds"
    insts = [ecole.sample("setcover", s, "default", n_rows=12, n_cols=24, density=0.25) for s in (1, 2)]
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
        for tag, extra in (("plain", []), ("vec", ["--save-vectors"])):
            argv = ["sample_chains.py", "--allow-test", "--spec", f"sc:{root}:{ckpt}", "--variant", "raw",
                    "controller.lp_schedule=never", "--variant", "off", "controller.lp_witness_min_fixed_frac=1.0",
                    "--k", "3", "--threads", "1", "--out", str(tmp_path / tag)] + extra
            monkeypatch.setattr("sys.argv", argv)
            assert sc.main() == 0
            rows[tag] = [json.loads(x) for x in (tmp_path / f"{tag}_shard0.jsonl").read_text().splitlines()]
    finally:
        torch.set_num_threads(n_threads)
    assert not (tmp_path / "plain_shard0.vectors.npz").exists()
    assert all("vectors" not in r for r in rows["plain"])

    def strip(r):
        r = json.loads(json.dumps(r))
        r.pop("vectors", None)
        for key in ("seconds", "seconds_per_sample", "timers"):
            r["samples"].pop(key)
        return r
    assert [strip(r) for r in rows["plain"]] == [strip(r) for r in rows["vec"]]
    vec = load_vectors(tmp_path / "vec_shard0.vectors.npz")
    assert len(vec) == len(rows["vec"]) == 4
    by_name = {i.name: i for i in insts}
    n_feasible = 0
    for line, r in enumerate(rows["vec"]):
        assert r["vectors"] == {"file": "vec_shard0.vectors.npz", "key": f"x_{line}"}
        X, meta = vec[(r["family"], r["instance"], r["variant"], r["ckpt"], r["config_hash"], r["seed"])]
        assert X.shape == (3, r["n"]) and meta["line"] == line
        for x, o in zip(X, r["samples"]["objectives"]):
            if o is None:
                assert np.isnan(x).all()
            else:
                ok, info = by_name[r["instance"]].verify(x)
                assert ok and info["objective"] == pytest.approx(o)
                n_feasible += 1
    assert n_feasible > 0


def test_sample_chains_refuses_a_shard_of_another_run(tmp_path, monkeypatch):
    """A shard already holding rows of other (family, ckpt, variant) triples is refused without
    --overwrite (a run reusing another run's --out prefix would erase its rows). Rows of this run's
    own triples (a re-run) are rewritten."""
    pytest.importorskip("torch")
    from cgmde.data.dataset import update_manifest, write_instance
    from cgmde.generators import ecole_gen as ecole

    sc = _script("sample_chains")
    mine = {("sc", "runs/new_s1/last.pt", "raw")}
    shard = tmp_path / "x_shard0.jsonl"
    assert sc.foreign_row_keys(shard, mine) == []                      # absent
    _write(shard, [_row("i0", "raw", [1.0], family="sc", ckpt="runs/new_s1/last.pt")])
    assert sc.foreign_row_keys(shard, mine) == []                      # own rows: a re-run
    _write(shard, [_row("i0", "raw", [1.0], family="sc", ckpt="runs/old_s0/last.pt"),
                   _row("i1", "raw", [1.0], family="sc", ckpt="runs/old_s0/last.pt")])
    assert sc.foreign_row_keys(shard, mine) == [("sc", "runs/old_s0/last.pt", "raw")]

    root = tmp_path / "ds"
    inst = ecole.sample("setcover", 1, "default", n_rows=12, n_cols=24, density=0.25)
    write_instance(root, "sc", "test", inst, None)
    update_manifest(root, "sc", split="test", names=[inst.name])
    before = shard.read_text()
    argv = ["sample_chains.py", "--allow-test", "--spec", f"sc:{root}:runs/new_s1/last.pt", "--variant", "raw",
            "controller.lp_schedule=never", "--k", "1", "--out", str(tmp_path / "x")]
    monkeypatch.setattr("sys.argv", argv)
    assert sc.main() == 2                                              # refused before any checkpoint is loaded
    assert shard.read_text() == before


def test_sample_chains_refuses_test_without_allow_test(tmp_path, monkeypatch, capsys):
    """--split test, given or by default, is refused without --allow-test (off by default), and so is a split or
    family that is a path, before any instance or checkpoint is read: the (synthetic) test split exists, Dataset and load_checkpoint raise if called, and no
    shard is written."""
    pytest.importorskip("torch")
    import cgmde.data.dataset as D
    import cgmde.train.train as T
    from cgmde.generators import ecole_gen as ecole

    root = tmp_path / "ds"
    inst = ecole.sample("setcover", 1, "default", n_rows=12, n_cols=24, density=0.25)
    D.write_instance(root, "sc", "test", inst, None)
    D.update_manifest(root, "sc", split="test", names=[inst.name])

    def no_read(*_a, **_k):
        raise AssertionError("data read before the test-split guard")
    monkeypatch.setattr(D, "Dataset", no_read)
    monkeypatch.setattr(T, "load_checkpoint", no_read)
    sc = _script("sample_chains")
    ck = tmp_path / "m.pt"
    tail = ["--variant", "raw", "controller.lp_schedule=never", "--k", "1", "--out", str(tmp_path / "x")]
    for spec, extra, msg in ((f"sc:{root}:{ck}", [], "--allow-test"),
                             (f"sc:{root}:{ck}", ["--split", "test"], "--allow-test"),
                             (f"sc:{root}:{ck}", ["--split", "./test", "--allow-test"], "got a path"),
                             (f"sc/test:{root}:{ck}", ["--split", ".", "--allow-test"], "got a path")):
        monkeypatch.setattr("sys.argv", ["sample_chains.py", "--spec", spec, *extra, *tail])
        with pytest.raises(SystemExit) as exc:
            sc.main()
        assert exc.value.code == 2 and msg in capsys.readouterr().err
    assert not list(tmp_path.glob("x_shard*"))
