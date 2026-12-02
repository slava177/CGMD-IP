#!/usr/bin/env python
"""CGMD-IP + CompleteSol: SCIP completion of partial chain samples, over saved K-sample vectors.

For every saved sample of a ``scripts/sample_chains.py --save-vectors`` row, keep a uniformly random
subset of ``int(coverage * n)`` of its variable values, hand them to SCIP as a PARTIAL solution and
let SCIP run for ``--time-limit`` seconds with ``heuristics/completesol/maxunknownrate = 0.999`` and
``limits/maxorigsol = 1``. These follow the CompleteSol step of Zeng et al. (2024): coverage 0.2
(0.1 on facility location) and a 1 s time limit. PySCIPOpt 6.2.1 / SCIP 10 default to 0.85 and 10,
and at 0.85 the completion heuristic silently skips a partial solution with more than 85 % unknowns,
so both parameters are set explicitly (`cgmde.search.complete_sol.CompleteSolSolver`).

Per sample ``j`` of a row (instance name ``s``, ``n`` variables) with a usable hint vector::

    rng = np.random.default_rng([seed, zlib.crc32(s.encode()), j])
    idx = rng.choice(n, int(coverage * n), replace=False)
    partial = NaN everywhere except partial[idx] = hint[idx]

so every variant, checkpoint and decode seed of an instance gets the SAME subsets (common random
numbers). The hint is the verified vector ``x_<line>`` of the sidecar. A sample whose chain found no
solution has none (its objective is ``None``) unless ``--drafts`` is given, which then uses the
chain's unverified draft ``u_<line>`` (``sample_chains.py --save-drafts``). NaN entries of a draft
stay unknown. An empty partial solution (coverage 0, or no finite value picked) is not offered at
all. A hint with no unknown left (coverage 1 on a verified vector) is a complete assignment and goes
to SCIP as a full warm start (`SCIPSolver` checks it and adds it as a solution).

**Success criterion.** A sample is feasible when SCIP returned a solution from ANY heuristic (or the
tree) within the time limit that passes ``Instance.verify`` on the original instance (`SCIPSolver`
re-verifies every solution), and its objective is SCIP's best verified one. Zeng et al. read the log
line of the completion heuristic instead (the completed partial solution itself). Rows record that
reading beside this one: per sample ``completesol`` (``found`` / ``failed`` / ``absent``, parsed from a
per-run SCIP log file) and ``completesol_objectives`` (the objective printed on the ``found`` line).

**Timing.** ``limits/time`` bounds SCIP's own clock, which is WALL time by default and includes
presolve, so the result depends on the machine and its load: run with ``--threads 1`` on an otherwise
idle CPU. Model construction is outside the limit (recorded as ``t_build``). Every sample gets a FRESH
SCIP model: with ``limits/maxorigsol = 1`` a reused model keeps the previous partial solution in its
original-solution storage and rejects the next one. The model is built from the `Instance` with
`SCIPSolver`'s static settings: ``misc/transsolsorig`` off, ``parallel/maxnthreads = --threads``,
SCIP's random seeds at 0 (its defaults).

**Output** (``<out>_shard<S>.jsonl``) is in the ``sample_chains.py`` row format, so
``scripts/paired_chains.py`` reads it: one row per input row, variant ``<variant>+cs``, the same
``ckpt`` / ``seed`` / ``overrides`` / ``reference``, ``config_hash`` = ``samples.config_hash`` =
``cs-v1-c<coverage>-t<time limit>[-s<seed>][-u]-<first 8 of the source config hash>`` (``-s`` for a
non-zero subset seed, ``-u`` with ``--drafts``), and a ``samples`` block with ``objectives``
(``None`` = no hint or nothing verified), ``n_feasible``, per-sample ``hint`` (``verified`` /
``draft`` / ``None``), ``n_known``, ``hint_objectives``, ``scip_status``, ``status``, ``n_sols``,
``wall``, ``solving_time``, ``completesol``, ``completesol_objectives``. Its ``seconds_per_sample``
counts the SCIP time only.

``--split`` defaults to test, which needs ``--allow-test`` as well. A selected row of another split
than ``--split`` (its ``split`` field, else its instance name's infix) is refused before its vectors
are read.

Example:
    complete_sol.py --rows 'results/val/sc_shard*.jsonl' --spec setcover_zeng:data/ecole_l1k --split val \\
        --variant frozen --coverage 0.2 --time-limit 1 --seed 0 --drafts --threads 1 --out results/val/sc_cs
"""
from __future__ import annotations

import argparse
import collections
import glob
import json
import math
import os
import re
import socket
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cgmde.search.complete_sol import MAXORIGSOL, MAXUNKNOWNRATE, CompleteSolSolver, subset  # noqa: E402
from cgmde.solver.scip import SCIPSettings  # noqa: E402

#: Version tag of the procedure in every row's config hash.
CS_VERSION = "v1"


# ---------------------------------------------------------------------------
def cs_config_hash(coverage: float, time_limit: float, seed: int, drafts: bool, source_hash) -> str:
    """The procedure's configuration tag (module docstring, "Output")."""
    h = f"cs-{CS_VERSION}-c{float(coverage)}-t{float(time_limit)}"
    if int(seed):
        h += f"-s{int(seed)}"
    if drafts:
        h += "-u"
    return h + f"-{str(source_hash)[:8]}"


def parse_completesol_log(text: str) -> tuple[str, float | None]:
    """The completion heuristic's reading of one SCIP log: ``('found', objective)`` for its "feasible
    solution found by completesol heuristic ... objective value X" line, ``('failed', None)`` for
    "completion of a partial solution failed", ``('absent', None)`` when neither appears (no partial
    solution, or the heuristic skipped it)."""
    for line in text.splitlines():
        low = line.lower()
        if "completion of a partial solution failed" in low:
            return "failed", None
        if "completesol heuristic" in low and "objective value" in low:
            try:
                return "found", float(line.split()[-1])
            except ValueError:
                return "found", None
    return "absent", None


def run_scip(inst, partial: np.ndarray | None, time_limit: float, threads: int, log_dir: str) -> dict:
    """One fresh CompleteSol SCIP run. Returns the per-sample record (module docstring)."""
    t0 = time.perf_counter()
    solver = CompleteSolSolver(inst, SCIPSettings(threads=int(threads)))
    t_build = time.perf_counter() - t0
    fd, log_path = tempfile.mkstemp(suffix=".log", dir=log_dir)
    os.close(fd)
    try:
        solver.set_logfile(log_path)
        res = solver.solve(float(time_limit), warm=partial)
        solver.set_logfile(None)
    finally:
        solver.close()
    try:
        cs, cs_obj = parse_completesol_log(Path(log_path).read_text(errors="replace"))
    finally:
        os.unlink(log_path)
    return {"objective": None if res.obj is None else float(res.obj), "status": res.status,
            "scip_status": res.scip_status, "n_sols": int(res.info.get("n_sols", 0) or 0),
            "wall": float(res.wall), "solving_time": res.info.get("solving_time"), "t_build": t_build,
            "completesol": cs, "completesol_objective": cs_obj,
            "warm_accepted": res.warm_accepted}


def samples_block(recs: list[dict | None], cfg_hash: str, extra: dict) -> dict:
    """A `sample_chains.py`-compatible samples block from per-sample records (None = no hint)."""
    k = len(recs)
    objs = [None if r is None else r["objective"] for r in recs]
    feas = [o for o in objs if o is not None]
    ran = [r for r in recs if r is not None]
    t_scip = float(sum(r["wall"] for r in ran))
    t_build = float(sum(r["t_build"] for r in ran))

    def col(key):
        return [None if r is None else r[key] for r in recs]
    out = {
        "k": k, "n_feasible": len(feas), "feasible_ratio": (len(feas) / k) if k else 0.0,
        "n_complete_decodes": len(feas), "solution_sources": {"scip": len(feas)} if feas else {},
        "objectives": objs, "best_objective": min(feas) if feas else None,
        "mean_feasible_objective": (sum(feas) / len(feas)) if feas else None,
        "seconds": t_scip + t_build, "seconds_per_sample": ((t_scip + t_build) / k) if k else None,
        "timers": {"t_scip": t_scip, "t_build": t_build},
        "status": col("status"), "scip_status": col("scip_status"), "n_sols": col("n_sols"),
        "wall": col("wall"), "solving_time": col("solving_time"), "completesol": col("completesol"),
        "completesol_objectives": col("completesol_objective"),
        "config_hash": cfg_hash,
    }
    out.update(extra)
    return out


# ---------------------------------------------------------------------------
def load_rows(patterns: list[str]) -> tuple[list[tuple[Path, int, dict]], int]:
    """``([(file, line, row) ...], n_duplicates)`` over the sorted files matching `patterns`, the
    first of each (family, instance, variant, ckpt, config_hash, seed) kept."""
    files = sorted({Path(f) for p in patterns for f in glob.glob(p)})
    seen: set = set()
    out, n_dup = [], 0
    for f in files:
        with f.open() as fh:
            for line, text in enumerate(fh):
                if not text.strip():
                    continue
                r = json.loads(text)
                key = (r.get("family"), r.get("instance"), r.get("variant"), r.get("ckpt"),
                       r.get("config_hash"), r.get("seed"))
                if key in seen:
                    n_dup += 1
                    continue
                seen.add(key)
                out.append((f, line, r))
    return out, n_dup


_SPLIT_RE = re.compile(r"_(train|val|test)_")


def row_split(r: dict) -> str:
    """A row's data split: its ``split`` field, else the ``_train_`` / ``_val_`` / ``_test_`` part of its
    instance name, else ``-``."""
    if r.get("split"):
        return str(r["split"])
    m = _SPLIT_RE.search(str(r.get("instance", "")))
    return m.group(1) if m else "-"


def split_guard_error(split: str, families: list[str], allow_test: bool) -> str | None:
    """Why the run may not read `split`, or ``None``: a split or family must be one directory name
    (`Dataset` reads ``<root>/<family>/<split>``), and ``--split test`` needs ``--allow-test``."""
    paths = [x for x in [split, *families] if not x or "/" in x or x in (".", "..")]
    if paths:
        return f"a split or family must be one directory name, got a path: {paths}"
    if split == "test" and not allow_test:
        return "--split test reads the test split: pass --allow-test as well, or name another split"
    return None


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rows", action="append", required=True, metavar="GLOB",
                    help="sample_chains.py rows written with --save-vectors (quoted glob, repeatable)")
    ap.add_argument("--spec", action="append", required=True, metavar="FAMILY:DATA",
                    help="dataset root of a family (rows of other families are skipped)")
    ap.add_argument("--split", default="test")
    ap.add_argument("--allow-test", action="store_true", help="permit --split test")
    ap.add_argument("--variant", action="append", default=None, help="keep only these variants")
    ap.add_argument("--ckpt", default=None, help="keep only rows whose ckpt contains this substring")
    ap.add_argument("--coverage", type=float, default=0.2,
                    help="kept share of the variables (0.2, and 0.1 on facility location in Zeng et al.)")
    ap.add_argument("--time-limit", type=float, default=1.0, help="SCIP limits/time, wall seconds")
    ap.add_argument("--seed", type=int, default=0, help="seed of the kept subsets")
    ap.add_argument("--drafts", action="store_true",
                    help="use the unverified draft (u_<line>) where the verified vector is NaN")
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--n-shards", type=int, default=1)
    ap.add_argument("--out", required=True, help="output prefix ('_shard<S>.jsonl' is appended)")
    args = ap.parse_args(argv)
    refusal = split_guard_error(args.split, [s.partition(":")[0] for s in args.spec], args.allow_test)
    if refusal:
        ap.error(refusal)
    if not (0.0 <= args.coverage <= 1.0):
        ap.error("--coverage must be in [0, 1]")
    if not (args.time_limit >= 0.0 and math.isfinite(args.time_limit)):
        ap.error("--time-limit must be a finite number >= 0")
    if not (0 <= args.shard < args.n_shards):
        ap.error("need 0 <= --shard < --n-shards")

    from cgmde.data.dataset import Dataset

    data = {}
    for s in args.spec:
        fam, sep, root = s.partition(":")
        if not sep or not fam or not root:
            ap.error(f"--spec expects FAMILY:DATA, got {s!r}")
        data[fam] = Dataset(root, fam, args.split)

    rows, n_dup = load_rows(args.rows)
    if not rows:
        ap.error(f"no row matches {args.rows}")
    sel = [(f, ln, r) for f, ln, r in rows
           if r.get("family") in data
           and (args.variant is None or r.get("variant") in args.variant)
           and (args.ckpt is None or args.ckpt in str(r.get("ckpt")))]
    other = [r for _f, _ln, r in sel if row_split(r) not in (args.split, "-")]
    if other:
        ap.error(f"{len(other)} selected rows are of another split than --split {args.split}, e.g. "
                 f"{other[0].get('family')} {other[0].get('instance')} ({row_split(other[0])})")
    no_vec = [r for _f, _ln, r in sel if not r.get("vectors")]
    if no_vec:
        ap.error(f"{len(no_vec)} selected rows carry no vector sidecar (write them with "
                 f"sample_chains.py --save-vectors), e.g. {no_vec[0]['family']} {no_vec[0]['instance']} "
                 f"{no_vec[0]['variant']}")
    if args.drafts:
        no_u = [r for _f, _ln, r in sel if not r["vectors"].get("drafts_key")]
        if no_u:
            ap.error(f"--drafts: {len(no_u)} selected rows have no drafts (write them with "
                     f"sample_chains.py --save-drafts)")
    if not sel:
        ap.error("no row survives the --spec / --variant / --ckpt filters")

    # shard by instance, each family on its own in dataset order (as sample_chains.py shards)
    by_inst: dict[tuple[str, str], list] = collections.defaultdict(list)
    for f, ln, r in sel:
        by_inst[(r["family"], r["instance"])].append((f, ln, r))
    mine = []
    for fam in data:
        names = sorted({i for fa, i in by_inst if fa == fam}, key=data[fam].index_of)
        mine += [(fam, name) for j, name in enumerate(names) if j % args.n_shards == args.shard]
    host = socket.gethostname()
    print(f"[complete_sol] {len(sel)} rows ({n_dup} duplicates dropped) over {len(by_inst)} instances; "
          f"shard {args.shard}/{args.n_shards}: {len(mine)} instances; coverage {args.coverage}, "
          f"time limit {args.time_limit} s, seed {args.seed}, drafts {args.drafts}, host {host}", flush=True)

    out = Path(f"{args.out}_shard{args.shard}.jsonl")
    out.parent.mkdir(parents=True, exist_ok=True)

    def vectors_of(f: Path, r: dict) -> tuple[np.ndarray, np.ndarray | None]:
        """The row's ``x_<line>`` (and ``u_<line>`` with --drafts), read from its sidecar through the
        row's pointer, member by member, so only this shard's rows are ever in memory. The member's
        ``meta_<line>`` must carry the row's identity."""
        ptr = r["vectors"]
        p = f.parent / ptr["file"]
        line = int(str(ptr["key"]).rpartition("_")[2])
        key = (r["family"], r["instance"], r["variant"], r["ckpt"], r["config_hash"], r["seed"])
        with np.load(p, allow_pickle=False) as z:
            meta = json.loads(str(z[f"meta_{line}"]))
            got = (meta.get("family"), meta.get("instance"), meta.get("variant"), meta.get("ckpt"),
                   meta.get("config_hash"), meta.get("seed"))
            if got != key:
                raise ValueError(f"{p}: {ptr['key']} belongs to {got}, not to the row {key}")
            X = z[ptr["key"]]
            U = z[ptr["drafts_key"]] if args.drafts else None
        return X, U

    with out.open("w") as fh, tempfile.TemporaryDirectory(prefix="complete_sol_") as log_dir:
        for fam, name in mine:
            ds = data[fam]
            inst, _pool = ds.load(ds.index_of(name))
            if inst.name != name:
                raise ValueError(f"{fam}: dataset entry {name!r} holds instance {inst.name!r}")
            group = sorted(by_inst[(fam, name)], key=lambda t: (str(t[0]), t[1]))
            for f, ln, r in group:
                if int(r["n"]) != inst.n:
                    raise ValueError(f"{fam} {name}: row n={r['n']} but the instance has n={inst.n}")
                X, U = vectors_of(f, r)
                if X.shape[1] != inst.n or len(r["samples"]["objectives"]) != X.shape[0]:
                    raise ValueError(f"{fam} {name} {r['variant']}: sidecar shape {X.shape} does not "
                                     f"match the row")
                recs, hints, n_known, hint_objs = [], [], [], []
                for j in range(X.shape[0]):
                    x = X[j]
                    if np.isfinite(x).all():
                        hint, kind = x, "verified"
                    elif U is not None and np.isfinite(U[j]).any():
                        hint, kind = U[j], "draft"
                    else:
                        recs.append(None)
                        hints.append(None)
                        n_known.append(0)
                        hint_objs.append(None)
                        continue
                    idx = subset(args.seed, name, j, inst.n, args.coverage)
                    partial = np.full(inst.n, np.nan)
                    partial[idx] = hint[idx]
                    known = int(np.isfinite(partial).sum())
                    recs.append(run_scip(inst, partial if known else None, args.time_limit,
                                         args.threads, log_dir))
                    hints.append(kind)
                    n_known.append(known)
                    hint_objs.append(r["samples"]["objectives"][j] if kind == "verified" else None)
                h = cs_config_hash(args.coverage, args.time_limit, args.seed, args.drafts, r.get("config_hash"))
                extra = {
                    "hint": hints, "n_known": n_known, "hint_objectives": hint_objs,
                    "coverage": float(args.coverage), "time_limit": float(args.time_limit),
                    "subset_seed": int(args.seed), "threads": int(args.threads),
                    "maxunknownrate": MAXUNKNOWNRATE, "maxorigsol": MAXORIGSOL, "host": host}
                smp = samples_block(recs, h, extra)
                row = {"family": fam, "ckpt": r.get("ckpt"), "instance": name, "n": inst.n, "m": inst.m,
                       "n_tokens": r.get("n_tokens"), "variant": f"{r['variant']}+cs",
                       "overrides": r.get("overrides"), "config_hash": h, "seed": r.get("seed"),
                       "device": "cpu", "reference": r.get("reference"),
                       "per_sample_budget_s": float(args.time_limit), "host": host,
                       "source": {"file": f.name, "line": ln, "variant": r["variant"],
                                  "config_hash": r.get("config_hash"), "vectors": r["vectors"]},
                       "samples": smp}
                fh.write(json.dumps(row) + "\n")
                fh.flush()
                print(f"  {fam} {name} {row['variant']:<16} feasible {smp['n_feasible']}/{smp['k']} "
                      f"best {smp['best_objective']} completesol {collections.Counter(smp['completesol'])}",
                      flush=True)
    print(f"[complete_sol] wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
