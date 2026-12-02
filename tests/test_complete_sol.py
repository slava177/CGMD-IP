"""`scripts/complete_sol.py` (CGMD-IP + CompleteSol) and the unverified-draft sidecar
(`decode_samples(..., return_drafts=True)`, `Proposer.record_draft`, `sample_chains.py --save-drafts`,
`cgmde.eval.vectors.append_drafts / load_drafts`).

The end-to-end tests share one tiny dataset and an untrained checkpoint on the CPU (module fixture).
The instances are small enough that SCIP proves optimality in milliseconds, so the 1 s wall-clock
limit never binds and the SCIP results are deterministic.
"""
from __future__ import annotations

import importlib.util
import json
import zlib
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]

RAW1 = ["controller.a_max=1", "controller.remask_policy=none", "controller.lp_schedule=never",
        "controller.proposal.in_block_propagation=false", "controller.proposal.admissible_filter=false",
        "controller.proposal.reveal_policy=binomial_random", "controller.proposal.block_cap_abs=1000000",
        "controller.proposal.block_cap_frac=0.0"]
# one reverse level: raw1 drafts EVERY token in one block, which propagation then refutes on these
# instances (an untrained model), so the chains fail with a complete draft
RAW1_LV1 = RAW1 + ["controller.proposal.n_levels=1"]
OFF = ["controller.lp_witness_min_fixed_frac=1.0"]
#: a confidence-ordered 64-level sampler at temperature 0.5
CONF64T05 = ["controller.lp_witness_min_fixed_frac=1.0", "controller.proposal.block_cap_abs=1000000",
             "controller.proposal.block_cap_frac=0.0", "controller.proposal.reveal_policy=fixed_confidence",
             "controller.proposal.confidence=top_prob", "controller.proposal.n_levels=64",
             "controller.proposal.temperature=0.5"]
TIMING = ("seconds", "seconds_per_sample", "timers")


def _script(name: str):
    spec = importlib.util.spec_from_file_location(f"cgmd_scripts_{name}", ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _rows(path: Path) -> list[dict]:
    return [json.loads(x) for x in path.read_text().splitlines() if x.strip()]


def _strip(r: dict) -> dict:
    r = json.loads(json.dumps(r))
    r.pop("vectors", None)
    for key in TIMING:
        r["samples"].pop(key)
    return r


def _tiny_model():
    from cgmde.config import reference_config
    from cgmde.train.train import make_model
    cfg = reference_config()
    cfg.model = cfg.model.replace(hidden=16, layers=2, head_hidden=16)
    return make_model(cfg, cfg.model.feature_config(), 0).eval(), cfg


# ---------------------------------------------------------------------------
# helpers of complete_sol.py
# ---------------------------------------------------------------------------
def test_subset_is_seeded_by_seed_instance_and_sample():
    cs = _script("complete_sol")
    a = cs.subset(0, "inst_7", 3, 1000, 0.2)
    assert a.size == 200 and np.unique(a).size == 200 and a.min() >= 0 and a.max() < 1000
    assert np.array_equal(a, cs.subset(0, "inst_7", 3, 1000, 0.2)), "same seed -> same subset"
    rng = np.random.default_rng([0, zlib.crc32(b"inst_7"), 3])
    assert np.array_equal(a, rng.choice(1000, 200, replace=False)), "the documented recipe"
    for other in (cs.subset(1, "inst_7", 3, 1000, 0.2), cs.subset(0, "inst_8", 3, 1000, 0.2),
                  cs.subset(0, "inst_7", 4, 1000, 0.2)):
        assert not np.array_equal(np.sort(a), np.sort(other))
    assert cs.subset(0, "x", 0, 7, 0.1).size == 0 and cs.subset(0, "x", 0, 31, 0.1).size == 3


def test_config_tags_and_log_parsing():
    cs = _script("complete_sol")
    assert cs.cs_config_hash(0.2, 1.0, 0, False, "9797243936c3") == "cs-v1-c0.2-t1.0-97972439"
    assert cs.cs_config_hash(0.1, 1.0, 2, True, "abc") == "cs-v1-c0.1-t1.0-s2-u-abc"
    found = ("feasible solution found by completesol heuristic after 0.0 seconds, objective value "
             "4.089000e+03\npresolving:\n")
    assert cs.parse_completesol_log(found) == ("found", 4089.0)
    assert cs.parse_completesol_log("completion of a partial solution failed (subproblem is "
                                    "infeasible)\n") == ("failed", None)
    assert cs.parse_completesol_log("presolving:\n") == ("absent", None)


def test_completesol_solver_sets_its_parameters_and_reads_the_log(tmp_path):
    """The two parameters differ from PySCIPOpt's defaults (0.85, 10), and a 20 % partial solution of
    a feasible vector is completed by the completion heuristic itself."""
    pytest.importorskip("pyscipopt")
    cs = _script("complete_sol")
    from cgmde.generators import ecole_gen as ecole
    inst = ecole.sample("setcover", 1, "default", n_rows=60, n_cols=120, density=0.05)
    s = cs.CompleteSolSolver(inst)
    try:
        assert s._model.getParam("heuristics/completesol/maxunknownrate") == pytest.approx(0.999)
        assert s._model.getParam("limits/maxorigsol") == 1
    finally:
        s.close()
    x = np.ones(inst.n)                                     # feasible for set cover
    partial = np.full(inst.n, np.nan)
    idx = cs.subset(0, inst.name, 0, inst.n, 0.2)
    partial[idx] = x[idx]
    rec = cs.run_scip(inst, partial, 1.0, 1, str(tmp_path))
    assert rec["completesol"] == "found" and rec["completesol_objective"] is not None
    assert rec["objective"] is not None and rec["objective"] <= rec["completesol_objective"] + 1e-9
    assert rec["warm_accepted"] is True
    assert list(tmp_path.iterdir()) == [], "the per-run log files are removed"
    bare = cs.run_scip(inst, None, 1.0, 1, str(tmp_path))
    assert bare["completesol"] == "absent" and bare["warm_accepted"] is None


# ---------------------------------------------------------------------------
# the draft sidecar
# ---------------------------------------------------------------------------
def test_draft_sidecar_round_trip_leaves_the_vectors_alone(tmp_path):
    from cgmde.eval.vectors import append_drafts, append_vectors, load_drafts, load_vectors
    path = tmp_path / "a_shard0.vectors.npz"
    meta = {"family": "f", "instance": "i0", "variant": "v", "ckpt": "c", "config_hash": "h", "seed": 0}
    x0 = np.array([[0.0, 1.0], [np.nan, np.nan]])
    u0 = np.array([[0.0, 1.0], [1.0, np.nan]])
    append_vectors(path, 0, x0, meta)
    assert append_drafts(path, 0, u0) == "u_0"
    append_vectors(path, 1, x0[:1], dict(meta, instance="i1"))           # a row without drafts
    with pytest.raises(ValueError, match="already present"):
        append_drafts(path, 0, u0)
    with pytest.raises(ValueError):
        append_drafts(path, 2, np.zeros(3))
    vec, dra = load_vectors(path), load_drafts(path)
    assert set(vec) == {("f", "i0", "v", "c", "h", 0), ("f", "i1", "v", "c", "h", 0)}
    assert np.array_equal(vec[("f", "i0", "v", "c", "h", 0)][0], x0, equal_nan=True)
    assert set(dra) == {("f", "i0", "v", "c", "h", 0)}
    U, m = dra[("f", "i0", "v", "c", "h", 0)]
    assert np.array_equal(U, u0, equal_nan=True) and m["line"] == 0


def test_decode_samples_drafts_do_not_change_the_chains():
    """return_drafts only records: blocks and vectors are identical with it on. A verified chain's
    draft is its solution. Raw1 chains whose single block was pruned have a complete, integral draft
    although nothing was verified."""
    torch = pytest.importorskip("torch")
    from cgmde.config import apply_overrides
    from cgmde.eval.run import decode_samples
    from cgmde.generators import ecole_gen as ecole
    model, cfg = _tiny_model()
    n_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        for inst in (ecole.sample("setcover", 3, "default", n_rows=30, n_cols=40, density=0.08),
                     ecole.sample("indset", 4, "default", n_nodes=30, affinity=4)):
            for ov in (RAW1_LV1, RAW1, CONF64T05, []):
                vcfg = apply_overrides(cfg, ov)
                a = decode_samples(inst, 4, model=model, cfg=vcfg, seed=0, return_vectors=True)
                b = decode_samples(inst, 4, model=model, cfg=vcfg, seed=0, return_vectors=True,
                                   return_drafts=True)
                c = decode_samples(inst, 4, model=model, cfg=vcfg, seed=0)
                Xa, Xb, U = a.pop("vectors"), b.pop("vectors"), b.pop("drafts")
                assert "drafts" not in a and "drafts" not in c and "vectors" not in c
                for d in (a, b, c):
                    for key in TIMING:
                        d.pop(key)
                assert a == b == c
                assert np.array_equal(Xa, Xb, equal_nan=True) and U.shape == (4, inst.n)
                for j, o in enumerate(b["objectives"]):
                    if o is not None:
                        assert np.array_equal(U[j], Xb[j])
                    else:
                        assert np.isnan(Xb[j]).all()
                        fin = np.isfinite(U[j])
                        assert np.array_equal(U[j][fin], np.round(U[j][fin])), "drafts are integral"
                if ov is RAW1_LV1:
                    assert all(o is None for o in b["objectives"]), "the one-block raw1 chains must fail"
                    assert np.isfinite(U).all(), "every token was drafted in the pruned block"
                    assert all(not inst.verify(u)[0] for u in U), "a draft here is infeasible"
    finally:
        torch.set_num_threads(n_threads)


def test_record_draft_keeps_a_pruned_raw_block():
    """Proposer level: with in-block propagation off, a refuted block is rolled back entirely and the
    proposal is empty, but last_draft still holds every drawn pair. The state and the proposal are
    those of a proposer that does not record."""
    pytest.importorskip("torch")
    from cgmde.config import apply_overrides
    from cgmde.controller.propose import Proposer
    from cgmde.features import build_static, root_lp
    from cgmde.generators import ecole_gen as ecole
    from cgmde.propagate import Propagator
    from cgmde.state import PartialState
    from cgmde.utils.budget import Timers
    model, cfg = _tiny_model()
    cfg = apply_overrides(cfg, RAW1_LV1)
    inst = ecole.sample("indset", 4, "default", n_nodes=30, affinity=4)
    feat = cfg.model.feature_config()
    static = build_static(inst, feat, *(root_lp(inst) if feat.lp_features else (None, None, None)))
    out = []
    for record in (False, True):
        p = Proposer(model, static, cfg.controller.proposal, feat, "cpu", Timers(), K=int(cfg.diffusion.K))
        p.record_draft = record
        state = PartialState(inst, static.tokens)
        prop = Propagator(inst)
        prop.propagate(state)
        before = state.fixed.copy()
        pred = p.predict([state])[0]
        bp = p.build_block(pred, state, prop, state.n_masked(), np.random.default_rng(0))
        out.append((bp.block, bp.prop_prunes, before, state.fixed.copy(), list(p.last_draft)))
    (b0, pr0, _, f0, d0), (b1, pr1, before, f1, d1) = out
    assert b0 == b1 == [] and pr0 == pr1 == 1, "the one-block raw proposal was refuted"
    assert np.array_equal(f0, f1) and np.array_equal(f1, before), "rolled back entirely, identically"
    assert d0 == [], "nothing is recorded while record_draft is off"
    assert sorted(t for t, _ in d1) == np.nonzero(before < 0)[0].tolist(), "every masked token drawn"


# ---------------------------------------------------------------------------
# end to end: sample_chains.py --save-drafts, then complete_sol.py
# ---------------------------------------------------------------------------
@pytest.fixture(scope="module")
def chains(tmp_path_factory):
    """Two tiny set-cover instances, an untrained checkpoint, and sample_chains.py rows written
    plain, with --save-vectors and with --save-drafts (variants raw1 with one level, and `off`)."""
    torch = pytest.importorskip("torch")
    from cgmde.data.dataset import update_manifest, write_instance
    from cgmde.generators import ecole_gen as ecole
    from cgmde.train.train import save_checkpoint
    tmp = tmp_path_factory.mktemp("cs")
    root = tmp / "ds"
    insts = [ecole.sample("setcover", s, "default", n_rows=30, n_cols=40, density=0.08) for s in (3, 5)]
    for inst in insts:
        write_instance(root, "sc", "test", inst, None)
    update_manifest(root, "sc", split="test", names=[i.name for i in insts])
    model, cfg = _tiny_model()
    ckpt = tmp / "m.pt"
    save_checkpoint(ckpt, model, cfg, cfg.model.feature_config(), 1, 0, 0.0, 0.0, None)
    sc = _script("sample_chains")
    n_threads = torch.get_num_threads()
    rows = {}
    mp = pytest.MonkeyPatch()
    try:
        for tag, extra in (("plain", []), ("vec", ["--save-vectors"]), ("dra", ["--save-drafts"])):
            argv = ["sample_chains.py", "--allow-test", "--spec", f"sc:{root}:{ckpt}", "--variant", "raw1", *RAW1_LV1,
                    "--variant", "off", *OFF, "--k", "3", "--threads", "1", "--out", str(tmp / tag)] + extra
            mp.setattr("sys.argv", argv)
            assert sc.main() == 0
            rows[tag] = _rows(tmp / f"{tag}_shard0.jsonl")
    finally:
        mp.undo()
        torch.set_num_threads(n_threads)
    return {"tmp": tmp, "root": root, "ckpt": ckpt, "insts": {i.name: i for i in insts}, "rows": rows}


def test_save_drafts_leaves_rows_and_vectors_unchanged(chains):
    from cgmde.eval.vectors import load_drafts, load_vectors
    tmp, rows = chains["tmp"], chains["rows"]
    assert not (tmp / "plain_shard0.vectors.npz").exists()
    assert all("vectors" not in r for r in rows["plain"])
    assert [_strip(r) for r in rows["plain"]] == [_strip(r) for r in rows["vec"]] == \
        [_strip(r) for r in rows["dra"]]
    for line, (rv, rd) in enumerate(zip(rows["vec"], rows["dra"])):
        assert rv["vectors"] == {"file": "vec_shard0.vectors.npz", "key": f"x_{line}"}
        assert rd["vectors"] == {"file": "dra_shard0.vectors.npz", "key": f"x_{line}", "drafts_key": f"u_{line}"}
    vec, dra = load_vectors(tmp / "vec_shard0.vectors.npz"), load_vectors(tmp / "dra_shard0.vectors.npz")
    assert set(vec) == set(dra)
    for key in vec:
        assert np.array_equal(vec[key][0], dra[key][0], equal_nan=True) and vec[key][1] == dra[key][1]
    assert load_drafts(tmp / "vec_shard0.vectors.npz") == {}
    with np.load(tmp / "vec_shard0.vectors.npz") as z:
        assert not any(n.startswith("u_") for n in z.files)
    U = load_drafts(tmp / "dra_shard0.vectors.npz")
    assert set(U) == set(dra)
    n_raw_failed = 0
    for key, (X, _m) in dra.items():
        for x, u in zip(X, U[key][0]):
            if np.isfinite(x).all():
                assert np.array_equal(x, u)
            elif key[2] == "raw1":
                assert np.isfinite(u).all() and np.array_equal(u, np.round(u))
                n_raw_failed += 1
    assert n_raw_failed == 6, "every one-level raw1 chain fails with a complete draft"


def _cs(chains, tag: str, *extra: str) -> list[dict]:
    cs = _script("complete_sol")
    tmp = chains["tmp"]
    src = "dra" if "--drafts" in extra else "vec"
    argv = ["--rows", str(tmp / f"{src}_shard*.jsonl"), "--spec", f"sc:{chains['root']}", "--allow-test", "--out",
            str(tmp / tag), *extra]
    assert cs.main(argv) == 0
    return _rows(tmp / f"{tag}_shard0.jsonl")


def test_coverage_one_is_at_least_as_good_as_the_verified_vector(chains):
    rows = _cs(chains, "cs_full", "--coverage", "1.0", "--variant", "off")
    assert rows and all(r["variant"] == "off+cs" for r in rows)
    src = {(r["instance"], r["seed"]): r for r in chains["rows"]["vec"] if r["variant"] == "off"}
    n = 0
    for r in rows:
        s = r["samples"]
        orig = src[(r["instance"], r["seed"])]["samples"]["objectives"]
        assert s["hint_objectives"] == orig and r["source"]["variant"] == "off"
        for o_hint, o, kind, known in zip(orig, s["objectives"], s["hint"], s["n_known"]):
            if o_hint is None:
                assert o is None and kind is None and known == 0
            else:
                assert kind == "verified" and known == r["n"]
                assert o is not None and o <= o_hint + 1e-9
                n += 1
    assert n > 0


def test_raw1_drafts_are_completed_and_rows_parse(chains):
    """--drafts turns the 0 %-feasible raw1 rows into a raw1 + CompleteSol row. The output is read by
    paired_chains.py like any chain row."""
    rows = _cs(chains, "cs_raw", "--drafts", "--seed", "3")
    raw = [r for r in rows if r["variant"] == "raw1+cs"]
    assert len(raw) == 2
    for r in raw:
        s = r["samples"]
        assert s["hint"] == ["draft"] * 3 and s["n_known"] == [int(0.2 * r["n"])] * 3
        assert s["config_hash"] == r["config_hash"] and r["config_hash"].startswith("cs-v1-c0.2-t1.0-s3-u-")
        assert s["n_feasible"] == sum(o is not None for o in s["objectives"])
        for o in s["objectives"]:
            assert o is None or np.isfinite(o)
    # the same seed gives the same subsets, hence the same rows (minus timing)
    again = _cs(chains, "cs_raw2", "--drafts", "--seed", "3")

    def core(r):
        r = _strip(r)
        for key in ("wall", "solving_time"):
            r["samples"].pop(key, None)
        return r
    assert [core(r) for r in rows] == [core(r) for r in again]

    pc = _script("paired_chains")
    groups, info = pc.load_groups([str(chains["tmp"] / "cs_raw_shard*.jsonl"),
                                   str(chains["tmp"] / "dra_shard*.jsonl")])
    assert info["without_samples"] == 0
    fg = groups["sc"]
    assert {k[1] for k in fg} == {"raw1", "off", "raw1+cs", "off+cs"}
    text, js = pc.report(groups, "m.pt:raw1", "m.pt:raw1+cs", None, n_boot=10, seed=0)
    assert "m.pt:raw1+cs" in text and js["sc"]["pairs"][0]["n_common"] == 2
    text, _ = pc.report(groups, None, None, "raw1", n_boot=0, seed=0)
    assert "raw1+cs" in text


def test_complete_sol_refuses_rows_without_what_it_needs(chains, capsys):
    cs = _script("complete_sol")
    tmp = chains["tmp"]
    base = ["--spec", f"sc:{chains['root']}", "--allow-test", "--out", str(tmp / "never")]
    for argv, msg in ((["--rows", str(tmp / "plain_shard*.jsonl"), *base], "carry no vector sidecar"),
                      (["--rows", str(tmp / "vec_shard*.jsonl"), "--drafts", *base], "have no drafts"),
                      (["--rows", str(tmp / "vec_shard*.jsonl"), "--variant", "nope", *base], "no row survives")):
        with pytest.raises(SystemExit):
            cs.main(argv)
        assert msg in capsys.readouterr().err
    # rows of another split than --split (the fixture's rows are test rows) are refused before their vectors
    with pytest.raises(SystemExit):
        cs.main(["--rows", str(tmp / "vec_shard*.jsonl"), "--spec", f"sc:{chains['root']}", "--split", "val",
                 "--out", str(tmp / "never")])
    assert "selected rows are of another split than --split val" in capsys.readouterr().err
    assert not (tmp / "never_shard0.jsonl").exists()
    # a pointer to another row's member is refused (the member's meta must carry the row's identity)
    bad = [json.loads(json.dumps(r)) for r in chains["rows"]["vec"]]
    bad[0]["vectors"]["key"] = bad[1]["vectors"]["key"]
    (tmp / "vec_bad.jsonl").write_text("".join(json.dumps(r) + "\n" for r in bad))
    with pytest.raises(ValueError, match="belongs to"):
        cs.main(["--rows", str(tmp / "vec_bad.jsonl"), "--spec", f"sc:{chains['root']}", "--allow-test",
                 "--out", str(tmp / "bad")])


def test_complete_sol_refuses_test_without_allow_test(chains, tmp_path, monkeypatch, capsys):
    """--split test, given or by default, is refused without --allow-test (off by default), and so is a split or
    family that is a path, before any row or instance is read: the fixture's rows and (synthetic) test split
    exist, Dataset and load_rows raise if called, and no shard is written."""
    import cgmde.data.dataset as D
    cs = _script("complete_sol")

    def no_read(*_a, **_k):
        raise AssertionError("data read before the test-split guard")
    monkeypatch.setattr(D, "Dataset", no_read)
    monkeypatch.setattr(cs, "load_rows", no_read)
    rows = ["--rows", str(chains["tmp"] / "vec_shard*.jsonl"), "--out", str(tmp_path / "x")]
    for spec, extra, msg in ((f"sc:{chains['root']}", [], "--allow-test"),
                             (f"sc:{chains['root']}", ["--split", "test"], "--allow-test"),
                             (f"sc:{chains['root']}", ["--split", "./test", "--allow-test"], "got a path"),
                             (f"sc/test:{chains['root']}", ["--split", ".", "--allow-test"], "got a path")):
        with pytest.raises(SystemExit) as exc:
            cs.main([*rows, "--spec", spec, *extra])
        assert exc.value.code == 2 and msg in capsys.readouterr().err
    assert not list(tmp_path.glob("x_shard*"))


def test_coverage_zero_offers_no_partial_solution(chains):
    """Coverage 0 keeps no value of the hint, so every sample runs plain SCIP (no partial solution)."""
    rows = _cs(chains, "cs_zero", "--coverage", "0.0", "--variant", "off")
    assert rows
    for r in rows:
        s = r["samples"]
        ran = [o for o, kind in zip(s["objectives"], s["hint"]) if kind is not None]
        assert ran and len(set(ran)) == 1               # the same plain SCIP run each time
        assert set(s["n_known"]) == {0} and set(c for c in s["completesol"] if c) == {"absent"}
