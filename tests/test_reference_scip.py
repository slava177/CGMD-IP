"""`scripts/reference_scip.py`: long SCIP runs warm-started from the stored best, written as a sidecar.

The new reference is never worse than the stored one (the stored best is offered as a full warm start
and kept when SCIP returns nothing better), sharding covers every instance exactly once, `data/` is not
touched, and `--summarize` keeps the last row per instance.
"""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from cgmde.data.dataset import update_manifest, write_instance
from cgmde.data.pool import SolutionPool
from cgmde.generators.ecole_gen import sample

ROOT = Path(__file__).resolve().parents[1]


def _script():
    spec = importlib.util.spec_from_file_location("cgmd_scripts_reference_scip", ROOT / "scripts" / "reference_scip.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _dataset(root: Path, n: int) -> list:
    """`n` small set-cover instances whose stored pool holds one deliberately poor cover (all ones)."""
    insts = [sample("setcover", 200 + s, "default", n_rows=30, n_cols=60, density=0.1) for s in range(n)]
    for k, inst in enumerate(insts):
        inst.name = f"sc_test_{k:03d}"
        allones = float(inst.c.sum())
        pool = SolutionPool(X=np.ones((1, inst.n)), objs=np.array([allones]), source=["all_ones"], ref_obj=allones)
        write_instance(root, "sc", "test", inst, pool)
    update_manifest(root, "sc", split="test", names=[i.name for i in insts])
    return insts


def test_new_reference_never_worse_and_shards_cover_everything(tmp_path, capsys):
    rs = _script()
    root = tmp_path / "ds"
    insts = _dataset(root, 3)
    before = sorted(p.read_bytes() for p in root.rglob("*") if p.is_file())
    for s in range(2):
        assert rs.main(["--spec", f"sc:{root}", "--split", "test", "--time-limit", "2", "--shard", str(s),
                        "--n-shards", "2", "--out", str(tmp_path / "r")]) == 0
    rows = [json.loads(x) for s in range(2) for x in (tmp_path / f"r_shard{s}.jsonl").read_text().splitlines()]
    assert sorted(r["instance"] for r in rows) == sorted(i.name for i in insts)
    for r in rows:
        assert r["ref_new"] <= r["ref_old"] + 1e-9
        assert r["warm_accepted"] is True
        assert r["improved"] == (r["ref_new"] < r["ref_old"] - 1e-9)
        assert r["dual_bound"] <= r["ref_new"] + 1e-6
    # the all-ones cover is far from optimal on these instances, so SCIP must improve it
    assert all(r["improved"] for r in rows)
    assert sorted(p.read_bytes() for p in root.rglob("*") if p.is_file()) == before     # data untouched
    table = rs.summarize(str(tmp_path / "r_shard*.jsonl"))
    assert "| sc | test | 3 |" in table


def test_summarize_keeps_the_last_row(tmp_path):
    rs = _script()
    f = tmp_path / "x_shard0.jsonl"
    base = {"family": "sc", "split": "test", "instance": "a", "ref_old": 10.0, "dual_bound": 5.0,
            "status": "feasible", "improved": False}
    f.write_text(json.dumps({**base, "ref_new": 10.0}) + "\n" + json.dumps({**base, "ref_new": 8.0, "improved": True}) + "\n")
    table = rs.summarize(str(f))
    # the summary layout (family, split, n, with ref, mean ref, optimal, mean wall): the LAST row (8.0) wins
    assert "| sc | test | 1 | 1 | 8.000 | 0 | nan |" in table


# ---------------------------------------------------------------------------------------------------------------------
# --warm-vectors: a longer reference warm-started from the vectors an earlier run saved. Synthetic instances only
# (small set covers under a split directory named "test" in tmp_path, as above): they solve to optimality in
# milliseconds, so no time limit binds.
# ---------------------------------------------------------------------------------------------------------------------
#: the keys of a row without the flag (the module docstring's, with obj_sign): what `--warm-vectors` must not change
ROW_KEYS = ["family", "split", "instance", "ref_old", "ref_new", "dual_bound", "status", "scip_status",
            "warm_accepted", "improved", "obj_sign", "time_limit", "wall", "n_nodes", "host"]


def _plain(root: Path, fams=("sc",), n: int = 2) -> dict:
    """`n` small set-cover instances per family of `fams` WITHOUT a pool (as the test sets): {family: [Instance]}."""
    out, seed = {}, 300
    for fam in fams:
        out[fam] = []
        for k in range(n):
            inst = sample("setcover", seed, "default", n_rows=30, n_cols=60, density=0.1)
            seed += 1
            inst.name = f"{fam}_test_{k:03d}"
            write_instance(root, fam, "test", inst, None)
            out[fam].append(inst)
        update_manifest(root, fam, split="test", names=[i.name for i in out[fam]])
    return out


def _vector(path: Path, x: np.ndarray, objective: float) -> None:
    """A saved best vector as the script writes one (x float32 on a pure IP, objective)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, x=np.asarray(x, dtype=np.float32), objective=float(objective))


def _base(prefix: Path, insts: dict) -> dict:
    """A fabricated earlier run under `prefix`, in the script's own formats: every instance's all-ones cover (feasible,
    far from optimal) as its saved best vector `<prefix>_vectors/<family>__<instance>.npz` and its row in
    `<prefix>_shard0.jsonl` (ref_new = the cover's cost). Returns {instance name: that cost}."""
    rows, cost = [], {}
    for fam, group in insts.items():
        for inst in group:
            ok, info = inst.verify(np.ones(inst.n))
            assert ok
            cost[inst.name] = float(info["objective"])
            _vector(Path(f"{prefix}_vectors") / f"{fam}__{inst.name}.npz", np.ones(inst.n), cost[inst.name])
            rows.append({"family": fam, "split": "test", "instance": inst.name, "ref_old": None,
                         "ref_new": cost[inst.name], "status": "feasible", "warm_accepted": None})
    Path(f"{prefix}_shard0.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    return cost


def _rows(prefix: Path, shards=(0,)) -> list:
    return [json.loads(x) for s in shards for x in Path(f"{prefix}_shard{s}.jsonl").read_text().splitlines()]


def _saved(prefix: Path, fam: str, inst) -> tuple:
    """(verified, re-verified objective, dtype of x) of the vector a run under `prefix` saved for `inst`."""
    with np.load(Path(f"{prefix}_vectors") / f"{fam}__{inst.name}.npz") as z:
        x, stored = z["x"], float(z["objective"])
    ok, info = inst.verify(np.asarray(x, dtype=np.float64))
    assert stored == pytest.approx(float(info["objective"]), rel=1e-12)
    return ok, float(info["objective"]), x.dtype


def _warm_args(root: Path, base: Path, out: Path, fams=("sc",)) -> list:
    return ([x for fam in fams for x in ("--spec", f"{fam}:{root}")]
            + ["--split", "test", "--time-limit", "5", "--warm-vectors", f"{base}_vectors", "--warm-refs",
               f"{base}_shard*.jsonl", "--out", str(out)])


def _count_solves(monkeypatch) -> list:
    """Every SCIPSolver.solve call from here on appends its warm vector (or None) to the returned list."""
    import cgmde.solver.scip as S
    calls, real = [], S.SCIPSolver.solve

    def solve(self, time_limit, **kw):
        calls.append(kw.get("warm"))
        return real(self, time_limit, **kw)
    monkeypatch.setattr(S.SCIPSolver, "solve", solve)
    return calls


def test_warm_vectors_improve_a_weak_reference_and_never_weaken_it(tmp_path, monkeypatch):
    """The saved vector is SCIP's warm start. ref_old = its re-verified objective = the earlier ref_new.
    ref_new = the better of it and the run's best. The best vector is saved as the earlier run saved its own."""
    rs = _script()
    root, base, out = tmp_path / "ds", tmp_path / "refs" / "t600", tmp_path / "refs" / "t3600"
    insts = _plain(root, n=3)
    cost = _base(base, insts)
    before = sorted(p.read_bytes() for p in tmp_path.rglob("*") if p.is_file())
    calls = _count_solves(monkeypatch)
    assert rs.main(_warm_args(root, base, out)) == 0
    rows = _rows(out)
    assert [r["instance"] for r in rows] == [i.name for i in insts["sc"]] and len(calls) == 3
    for r, inst, warm in zip(rows, insts["sc"], calls):
        assert warm is not None and warm.dtype == np.float64 and np.array_equal(warm, np.ones(inst.n))
        assert list(r) == ROW_KEYS + ["warm_vector"]                       # one more key, no "error"
        assert r["warm_vector"] == str(Path(f"{base}_vectors") / f"sc__{inst.name}.npz")
        assert r["ref_old"] == cost[inst.name] and r["warm_accepted"] is True
        assert r["ref_new"] < r["ref_old"] and r["improved"] is True       # all-ones is far from optimal
        assert r["status"] == "optimal" and r["scip_status"] == "optimal"
        assert r["dual_bound"] == pytest.approx(r["ref_new"], abs=1e-6) and r["time_limit"] == 5.0
        ok, obj, dtype = _saved(out, "sc", inst)
        assert ok and obj == r["ref_new"] and dtype == np.float32          # as the earlier run saved its own
    # the inputs (data, the earlier rows and vectors) are untouched
    after = sorted(p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()
                   and not str(p).startswith(str(out)))
    assert after == before


def test_warm_vectors_chain_from_the_script_own_cold_run(tmp_path):
    """The vectors and rows a run WITHOUT the flag wrote are what a later run WITH it reads:
    ref_old equals the cold run's ref_new exactly. An already optimal reference stays (ref_new = ref_old).
    And the warm run's own outputs chain again."""
    rs = _script()
    root = tmp_path / "ds"
    insts = _plain(root, n=2)
    a, b, c = (tmp_path / "r" / x for x in "abc")
    assert rs.main(["--spec", f"sc:{root}", "--split", "test", "--time-limit", "5", "--out", str(a)]) == 0
    cold = {r["instance"]: r for r in _rows(a)}
    assert all(list(r) == ROW_KEYS and r["ref_old"] is None and r["warm_accepted"] is None for r in cold.values())
    for prev, nxt in ((a, b), (b, c)):
        assert rs.main(_warm_args(root, prev, nxt)) == 0
        for r, inst in zip(_rows(nxt), insts["sc"]):
            assert r["ref_old"] == cold[inst.name]["ref_new"] == r["ref_new"]
            assert r["warm_accepted"] is True and r["improved"] is False and r["status"] == "optimal"
            assert _saved(nxt, "sc", inst)[:2] == (True, r["ref_new"])


def test_warm_vector_errors_are_error_rows_never_a_cold_run(tmp_path, monkeypatch, capsys):
    """A missing, unreadable, unverifiable or mismatching vector is an error row and a nonzero exit, never a
    cold run. The other instances of the shard are still solved."""
    rs = _script()
    root, base, out = tmp_path / "ds", tmp_path / "refs" / "t600", tmp_path / "refs" / "t3600"
    insts = _plain(root, n=11)["sc"]
    cost = _base(base, {"sc": insts})
    vec = lambda k: Path(f"{base}_vectors") / f"sc__{insts[k].name}.npz"      # noqa: E731
    row = lambda k, **kw: {"family": "sc", "split": "test", "instance": insts[k].name,   # noqa: E731
                           "ref_new": cost[insts[k].name], **kw}
    vec(1).unlink()                                                          # 1: missing
    vec(2).write_bytes(b"not an npz file")                                   # 2: unreadable
    np.savez_compressed(vec(3), x=np.ones(insts[3].n, dtype=np.float32))     # 3: no stored objective
    _vector(vec(4), np.zeros(insts[4].n), 0.0)                               # 4: infeasible (covers nothing)
    _vector(vec(5), np.ones(insts[5].n + 1), cost[insts[5].name])            # 5: another instance's shape
    _vector(vec(6), np.ones(insts[6].n), cost[insts[6].name] - 1.0)          # 6: stored objective is not the vector's
    rows_file = Path(f"{base}_shard0.jsonl")
    lines = [json.loads(x) for x in rows_file.read_text().splitlines()]
    assert [r["instance"] for r in lines] == [i.name for i in insts]
    lines[7]["ref_new"] = cost[insts[7].name] * (1 + 1e-6)                   # 7: the earlier row has another value
    lines[9]["ref_new"] = None                                               # 9: the earlier row has no reference
    del lines[8]                                                             # 8: no earlier row
    rows_file.write_text("".join(json.dumps(r) + "\n" for r in lines))
    Path(f"{base}_shard1.jsonl").write_text(json.dumps(row(10)) + "\n")      # 10: two earlier rows
    calls = _count_solves(monkeypatch)
    assert rs.main(_warm_args(root, base, out)) == 1                         # a nonzero exit
    rows = _rows(out)
    assert [r["instance"] for r in rows] == [i.name for i in insts]          # one row per instance, in order
    good, bad = rows[0], rows[1:]
    assert "error" not in good and good["ref_old"] == cost[insts[0].name] and good["ref_new"] < good["ref_old"]
    assert len(calls) == 1 and np.array_equal(calls[0], np.ones(insts[0].n))    # ONE solve: the error rows ran none
    want = ["is missing", "is unreadable", "is unreadable (KeyError", "fails Instance.verify (rows_violated)",
            "fails Instance.verify (shape)", "stores the objective", "re-verifies at", "0 reference rows",
            "has ref_new None", "2 reference rows"]
    for r, inst, msg in zip(bad, insts[1:], want):
        assert list(r) == ROW_KEYS + ["warm_vector", "error"] and msg in r["error"], (inst.name, r["error"])
        assert r["ref_new"] is None and r["ref_old"] is None and r["status"] == "error"
        assert r["scip_status"] is None and r["warm_accepted"] is None and r["wall"] is None
        assert r["dual_bound"] is None and r["improved"] is False
    assert sorted(p.name for p in Path(f"{out}_vectors").iterdir()) == [f"sc__{insts[0].name}.npz"]
    err = capsys.readouterr().err
    assert err.count("ERROR, not solved") == 10
    # the summary still reads such rows: 11 instances, one with a reference
    assert "| sc | test | 11 | 1 |" in rs.summarize(f"{out}_shard*.jsonl")


def test_warm_vectors_with_a_pool_are_refused_before_any_output(tmp_path, monkeypatch, capsys):
    """A pool and --warm-vectors together are refused (exit 2, nothing written, nothing solved). The same
    data without the flag still warm-starts from the pool."""
    rs = _script()
    root, base, out = tmp_path / "ds", tmp_path / "refs" / "t600", tmp_path / "out" / "t3600"
    insts = _dataset(root, 2)                                                # every instance with a stored pool
    _base(base, {"sc": insts})
    calls = _count_solves(monkeypatch)
    args = ["--spec", f"sc:{root}", "--split", "test", "--time-limit", "5", "--out", str(out)]
    assert rs.main(args + ["--warm-vectors", f"{base}_vectors", "--warm-refs", f"{base}_shard*.jsonl"]) == 2
    err = capsys.readouterr().err
    assert err.startswith("REFUSED: ") and "a pool and --warm-vectors together are refused" in err
    assert "sc/sc_test_000" in err and "2 instance(s)" in err
    assert not calls and not out.parent.exists()                             # no row file, no vector directory
    # a shard without a pooled instance is not refused: one plain instance beside the pooled ones, alone in its shard
    plain = _plain(tmp_path / "ds2", n=1)
    plain["sc"][0].name = "sc_plain"
    write_instance(root, "sc", "test", plain["sc"][0], None)
    update_manifest(root, "sc", split="test", names=["sc_plain"])
    base2 = tmp_path / "refs2" / "t600"
    _base(base2, plain)
    warm = ["--warm-vectors", f"{base2}_vectors", "--warm-refs", f"{base2}_shard*.jsonl", "--n-shards", "3"]
    assert rs.main(args + warm + ["--shard", "2"]) == 0 and len(calls) == 1
    assert [r["instance"] for r in _rows(out, (2,))] == ["sc_plain"]
    assert rs.main(args + warm + ["--shard", "0"]) == 2 and not Path(f"{out}_shard0.jsonl").exists()
    # without the flag: the pool path, as before
    assert rs.main(args) == 0
    pooled = _rows(out)[:2]
    assert all(r["warm_accepted"] is True and r["ref_old"] is not None and list(r) == ROW_KEYS for r in pooled)


def test_warm_run_refuses_to_overwrite_what_it_reads(tmp_path, capsys):
    """A --warm-vectors run whose own row file or vector directory is the earlier run's is refused before it writes:
    the earlier vectors are not under git and could not be restored."""
    rs = _script()
    root, base = tmp_path / "ds", tmp_path / "refs" / "t600"
    insts = _plain(root, n=1)
    _base(base, insts)
    copy = tmp_path / "copy"                                                 # the same vectors in another directory
    copy.mkdir()
    for p in Path(f"{base}_vectors").iterdir():
        (copy / p.name).write_bytes(p.read_bytes())
    before = {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}
    assert rs.main(_warm_args(root, base, base)) == 2                        # its vector directory is the earlier one
    assert "own vector directory" in capsys.readouterr().err
    other = tmp_path / "refs" / ".." / "refs" / "t600"                       # ... through another spelling
    assert rs.main(_warm_args(root, base, other)) == 2
    assert "own vector directory" in capsys.readouterr().err
    args = _warm_args(root, base, base)                                      # its row file is an earlier row file
    args[args.index("--warm-vectors") + 1] = str(copy)
    assert rs.main(args) == 2
    assert "is one of the reference rows" in capsys.readouterr().err
    assert {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()} == before
    # elsewhere the same call runs
    args[args.index("--out") + 1] = str(tmp_path / "new" / "t3600")
    assert rs.main(args) == 0 and len(_rows(tmp_path / "new" / "t3600")) == 1


def test_without_the_flag_nothing_changes(tmp_path, capsys):
    """Default-off: no --warm-vectors, no extra key, the plain messages and exit code. --warm-refs alone is inert.
    `work_list` is the work order (spec order, each family in manifest order, --max-instances per family)."""
    rs = _script()
    root = tmp_path / "ds"
    insts = _plain(root, fams=("fa", "fb"), n=3)
    specs = ["--spec", f"fb:{root}", "--spec", f"fa:{root}"]
    args = specs + ["--split", "test", "--time-limit", "5"]
    assert rs.main(args + ["--out", str(tmp_path / "x")]) == 0
    printed = capsys.readouterr()
    assert printed.err == "" and "warm" not in printed.out
    assert printed.out.splitlines()[0].startswith("[refs] 6 instances, shard 0/1: 6; 5 s each on ")
    assert printed.out.splitlines()[-1] == f"[refs] wrote {tmp_path / 'x'}_shard0.jsonl"
    assert rs.main(args + ["--warm-refs", str(tmp_path / "nothing*.jsonl"), "--out", str(tmp_path / "y")]) == 0
    x, y = _rows(tmp_path / "x"), _rows(tmp_path / "y")
    assert [r["instance"] for r in x] == [i.name for f in ("fb", "fa") for i in insts[f]]
    drop = ("wall", "n_nodes")                                               # the only run-dependent values
    assert [{k: v for k, v in r.items() if k not in drop} for r in x] == \
           [{k: v for k, v in r.items() if k not in drop} for r in y]
    assert all(list(r) == ROW_KEYS and r["ref_old"] is None and r["warm_accepted"] is None for r in x)
    assert rs.work_list([f"fb:{root}", f"fa:{root}"], "test") == [("fb", str(root), i) for i in range(3)] + \
           [("fa", str(root), i) for i in range(3)]
    assert rs.work_list([f"fb:{root}", f"fa:{root}"], "test", 2) == [("fb", str(root), 0), ("fb", str(root), 1),
                                                                      ("fa", str(root), 0), ("fa", str(root), 1)]
    half = ["--max-instances", "2", "--shard", "1", "--n-shards", "2", "--out", str(tmp_path / "z")]
    assert rs.main(args + half) == 0
    assert [r["instance"] for r in _rows(tmp_path / "z", (1,))] == [insts["fb"][1].name, insts["fa"][1].name]


def test_same_is_relative_1e9_and_base_rows_keep_every_row(tmp_path, capsys):
    rs = _script()
    assert rs.same(1e6, 1e6 + 5e-4) and not rs.same(1e6, 1e6 + 2e-3)         # 5e-10 and 2e-9 of the value
    assert rs.same(-12345.678901234, -12345.678901234 * (1 + 5e-10))
    assert not rs.same(-12345.678901234, -12345.678901234 * (1 + 2e-9))
    assert rs.same(0.0, 5e-10) and not rs.same(0.0, 2e-9)                    # the scale never below 1
    assert not rs.same(float("nan"), 1.0) and not rs.same(1.0, float("inf"))
    k = {"family": "sc", "split": "test", "instance": "a"}
    (tmp_path / "b_shard0.jsonl").write_bytes(
        (json.dumps({**k, "ref_new": 3.0}) + "\n\n").encode() + b"\x00\x00\x00\n" + b"{broken\n" + b"[1]\n"
        + (json.dumps({**k, "ref_new": 2.0}) + "\n" + json.dumps({**k, "instance": "b"}) + "\n").encode())
    base = rs.base_rows(str(tmp_path / "b_shard*.jsonl"))
    assert dict(base) == {("sc", "test", "a"): [3.0, 2.0], ("sc", "test", "b"): [None]}
    assert "skipped 3 NUL-damaged or unreadable line(s)" in capsys.readouterr().err
    with pytest.raises(rs.WarmError, match="2 reference rows"):
        rs.base_ref(base, ("sc", "test", "a"), "p")
    for bad in (None, True, "3", float("nan")):
        with pytest.raises(rs.WarmError, match="has ref_new"):
            rs.base_ref({("sc", "test", "a"): [bad]}, ("sc", "test", "a"), "p")
    assert rs.base_ref({("sc", "test", "a"): [3]}, ("sc", "test", "a"), "p") == 3.0
