#!/usr/bin/env python
"""Reference values: one long single-thread SCIP run per instance (cold, or warm-started from a stored pool's best).

An instance without a stored pool (the test splits are generated with --no-harvest) is solved COLD: SCIP, default
settings, one thread, seed 0, --time-limit seconds. With a pool its best member is offered as a full warm start and the
reference is never worse than it. The result is a SIDECAR (JSONL rows, one per instance). `data/` is never modified.

Rows: ``{family, split, instance, ref_old, ref_new, dual_bound, status, scip_status, warm_accepted, improved,
obj_sign, time_limit, wall, n_nodes, host}``. ``ref_new`` is the best verified objective (minimization form) known after the run
(``Instance.verify`` through `SCIPSolver`), ``None`` if SCIP found nothing and no pool exists. ``ref_old`` is the
stored pool's best (``None`` without a pool). ``--summarize`` prints, per family, the mean reference and the number of
instances proved optimal.

``--warm-vectors DIR`` (off by default) warm-starts a longer run from the vectors an earlier run saved, so the longer
reference is never weaker than the earlier one. Per instance the saved best vector ``DIR/<family>__<instance>.npz``
(arrays ``x`` and ``objective``, as this script writes them into ``<out>_vectors/``) is loaded, verified on the instance
(``Instance.verify``) and checked: its re-verified objective must equal, at relative 1e-9, the instance's ``ref_new``
among the earlier run's reference rows ``--warm-refs`` (exactly one row of the instance) and the objective the file
stores. It is then SCIP's warm start. ``ref_old`` is its re-verified objective and ``ref_new`` the better of it
and the run's best verified objective, so never weaker than the earlier reference. The row also names the file
(``warm_vector``). A missing, unreadable, unverifiable or mismatching vector is never solved cold: the instance gets an
ERROR ROW (``ref_new`` null, ``status`` "error", the reason under ``error``) and the run exits 1 after its other
instances. The run is REFUSED (exit 2, nothing written) when an instance of the shard has a stored pool (two warm
starts), or when it would overwrite the vectors or the rows it is checked against. Without the flag nothing changes.

Example:
    reference_scip.py --spec setcover_zeng:data/ecole_test --spec auction_zeng:data/ecole_test --split test \\
        --time-limit 600 --shard 0 --n-shards 60 --out results/refs/t600
    reference_scip.py --summarize 'results/refs/t600_shard*.jsonl'
    reference_scip.py --spec indset_zeng:data/ecole_test --split test --time-limit 3600 --seed 0 \\
        --warm-vectors results/refs/t600_vectors --warm-refs 'results/refs/t600_shard*.jsonl' \\
        --shard 0 --n-shards 100 --out results/refs/t3600
"""
from __future__ import annotations

import argparse
import collections
import glob
import json
import math
import socket
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

#: the relative tolerance of `same`
RTOL = 1e-9


class WarmError(Exception):
    """A warm vector that is missing, unreadable, unverifiable or mismatching: an error row, never a cold run."""


def same(a: float, b: float) -> bool:
    """`a` equals `b` at relative 1e-9 (the scale never below 1, as the rows' ``improved`` reads a difference). Never
    true for a value that is not finite."""
    a, b = float(a), float(b)
    return math.isfinite(a) and math.isfinite(b) and abs(a - b) <= RTOL * max(1.0, abs(b))


def work_list(specs: list, split: str, max_instances: int | None = None) -> list:
    """``[(family, root, index)]``: the instances of every ``FAMILY:DATA`` spec in the order given, each family in its
    `Dataset` order (at most `max_instances` of each). Shard k of n holds the entries j with j % n == k."""
    from cgmde.data.dataset import Dataset

    work = []
    for spec in specs:
        fam, root = spec.split(":", 1)
        dset = Dataset(root, fam, split)
        n = len(dset) if not max_instances else min(len(dset), max_instances)
        work += [(fam, root, i) for i in range(n)]
    return work


def base_rows(pattern: str) -> dict:
    """``{(family, split, instance): [ref_new, ...]}`` of the reference rows under `pattern`, EVERY row kept (unlike
    `load_rows`, where the last row wins: an instance with several rows has no single reference). NUL-damaged or
    unreadable lines are skipped and counted."""
    rows, n_bad = collections.defaultdict(list), 0
    for f in sorted(glob.glob(pattern)):
        with open(f, "rb") as fh:
            for raw in fh:
                if not raw.strip():
                    continue
                try:
                    if b"\x00" in raw:
                        raise ValueError("NUL")
                    r = json.loads(raw.decode())
                    key = (r["family"], r["split"], r["instance"])
                except (ValueError, KeyError, TypeError):
                    n_bad += 1
                    continue
                rows[key].append(r.get("ref_new"))
    if n_bad:
        print(f"[refs] skipped {n_bad} NUL-damaged or unreadable line(s) under {pattern!r}", file=sys.stderr)
    return rows


def base_ref(base: dict, key: tuple, pattern: str) -> float:
    """The one ``ref_new`` of instance `key` = (family, split, instance) in `base` (`base_rows`), else `WarmError`."""
    refs = base.get(key, [])
    if len(refs) != 1:
        raise WarmError(f"{len(refs)} reference rows of the instance under {pattern!r} (exactly one is needed)")
    v = refs[0]
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
        raise WarmError(f"the instance's reference row under {pattern!r} has ref_new {v!r}")
    return float(v)


def load_warm(inst, path: Path) -> tuple:
    """``(x, objective)`` of the saved best vector `path` (arrays ``x`` and ``objective``, as this script writes them
    into ``<out>_vectors/``): `x` as float64, verified on `inst` (``Instance.verify``). `objective` its re-verified
    objective, which the stored one must equal (`same`). `WarmError` with the reason otherwise."""
    if not path.is_file():
        raise WarmError(f"the warm vector {path} is missing")
    try:
        with np.load(path) as z:
            x, stored = np.asarray(z["x"], dtype=np.float64), float(z["objective"])
    except Exception as exc:                             # noqa: BLE001 -- whatever makes the file unreadable
        raise WarmError(f"the warm vector {path} is unreadable ({type(exc).__name__}: {exc})") from None
    ok, info = inst.verify(x)
    if not ok:
        raise WarmError(f"the warm vector {path} fails Instance.verify ({info.get('reason')})")
    obj = float(info["objective"])
    if not same(stored, obj):
        raise WarmError(f"the warm vector {path} stores the objective {stored!r} and re-verifies at {obj!r}")
    return x, obj


def warm_refusal(mine: list, split: str, warm_dir: Path, warm_refs: str, out: Path, vec_dir: Path) -> str | None:
    """Why a ``--warm-vectors`` run is refused before it writes anything, or None: an instance of the shard with a
    stored pool (a pool and --warm-vectors together are refused), or a run that would overwrite what it reads (the
    warm vectors by its own ``<out>_vectors/``, a reference row file by its own rows)."""
    from cgmde.data.dataset import Dataset

    dsets, pooled = {}, []
    for fam, root, i in mine:
        if (fam, root) not in dsets:
            dsets[(fam, root)] = Dataset(root, fam, split)
        if dsets[(fam, root)].paths(i)[1].exists():
            pooled.append(f"{fam}/{dsets[(fam, root)].names[i]}")
    if pooled:
        return (f"--warm-vectors with a stored pool: {len(pooled)} instance(s) of this shard have one ("
                + ", ".join(pooled[:3]) + (", ..." if len(pooled) > 3 else "") + "); a pool and --warm-vectors "
                "together are refused")
    if vec_dir.resolve() == warm_dir.resolve():
        return f"--warm-vectors {warm_dir} is this run's own vector directory {vec_dir}: it would be overwritten"
    if out.resolve() in {Path(f).resolve() for f in glob.glob(warm_refs)}:
        return f"this run's row file {out} is one of the reference rows {warm_refs!r}: it would be overwritten"
    return None


def load_rows(pattern: str) -> dict:
    """Rows keyed by (family, split, instance). The last row wins. NUL-damaged lines are skipped and counted."""
    rows, n_bad = {}, 0
    for f in sorted(glob.glob(pattern)):
        with open(f, "rb") as fh:
            for raw in fh:
                if b"\x00" in raw:
                    n_bad += 1
                    continue
                line = raw.decode().strip()
                if line:
                    r = json.loads(line)
                    rows[(r["family"], r["split"], r["instance"])] = r
    if n_bad:
        print(f"[refs] skipped {n_bad} NUL-damaged line(s) under {pattern!r}", file=sys.stderr)
    return rows


def summarize(pattern: str) -> str:
    rows = load_rows(pattern)
    if not rows:
        return f"no rows match {pattern!r}"
    by = collections.defaultdict(list)
    for r in rows.values():
        by[(r["family"], r["split"])].append(r)
    out = ["| family | split | n | with ref | mean ref (min form) | optimal | mean wall s |",
           "|---|---|---|---|---|---|---|"]
    for (fam, split), rs in sorted(by.items()):
        ref = np.array([r["ref_new"] for r in rs if r["ref_new"] is not None], dtype=np.float64)
        walls = [r["wall"] for r in rs if r.get("wall") is not None]
        out.append(f"| {fam} | {split} | {len(rs)} | {ref.size} | {ref.mean() if ref.size else float('nan'):.3f} | "
                   f"{sum(r['status'] == 'optimal' for r in rs)} | {np.mean(walls) if walls else float('nan'):.0f} |")
    return "\n".join(out)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--summarize", default=None, metavar="GLOB", help="print the per-family summary and exit")
    ap.add_argument("--spec", action="append", default=[], metavar="FAMILY:DATA")
    ap.add_argument("--split", default="test")
    ap.add_argument("--time-limit", type=float, default=600.0, help="SCIP seconds per instance")
    ap.add_argument("--seed", type=int, default=0, help="SCIP randomization seed")
    ap.add_argument("--max-instances", type=int, default=None, help="per family (default: all)")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--n-shards", type=int, default=1)
    ap.add_argument("--out", default=None, help="output prefix ('_shard<K>.jsonl' is appended)")
    ap.add_argument("--warm-vectors", default=None, metavar="DIR",
                    help="warm-start every instance from DIR/<family>__<instance>.npz (the best vector an earlier run "
                         "saved into its <out>_vectors/), verified and checked against --warm-refs. A missing, "
                         "unverifiable or mismatching vector is an error row and exit 1, never a cold run. Refused "
                         "(exit 2) for an instance with a stored pool (default: off)")
    ap.add_argument("--warm-refs", default=None, metavar="GLOB",
                    help="with --warm-vectors (required there): the reference rows of the run that saved the vectors. "
                         "A vector's re-verified objective must equal its instance's ref_new there at relative 1e-9")
    args = ap.parse_args(argv)
    if args.summarize:
        print(summarize(args.summarize))
        return 0
    if not args.spec or not args.out:
        ap.error("--spec and --out are required unless --summarize is given")
    if args.warm_vectors is not None and not args.warm_refs:
        ap.error("--warm-vectors needs --warm-refs (the reference rows of the run that saved the vectors)")

    from cgmde.data.dataset import Dataset
    from cgmde.solver.scip import SCIPSettings, SCIPSolver

    work = work_list(args.spec, args.split, args.max_instances)
    mine = [w for j, w in enumerate(work) if j % args.n_shards == args.shard]
    out = Path(f"{args.out}_shard{args.shard}.jsonl")
    # the best vector per instance, so a longer reference later can be warm-started from it and never be weaker:
    # <out>_vectors/<family>__<instance>.npz
    vec_dir = Path(f"{args.out}_vectors")
    warm_dir, base = None, {}
    if args.warm_vectors is not None:                    # the refusals, before anything is written
        warm_dir = Path(args.warm_vectors)
        why = warm_refusal(mine, args.split, warm_dir, args.warm_refs, out, vec_dir)
        if why:
            print(f"REFUSED: {why}", file=sys.stderr)
            return 2
        base = base_rows(args.warm_refs)
    out.parent.mkdir(parents=True, exist_ok=True)
    vec_dir.mkdir(parents=True, exist_ok=True)
    host = socket.gethostname()
    print(f"[refs] {len(work)} instances, shard {args.shard}/{args.n_shards}: {len(mine)}; "
          f"{args.time_limit:.0f} s each on {host}", flush=True)
    if warm_dir is not None:
        print(f"[refs] warm vectors from {warm_dir}, each checked against {args.warm_refs!r}", flush=True)
    n_err = 0
    with open(out, "w") as fh:
        for fam, root, i in mine:
            inst, pool = Dataset(root, fam, args.split).load(i)
            warm, ref_old, extra = None, None, {}
            if warm_dir is not None:
                vec = warm_dir / f"{fam}__{inst.name}.npz"
                extra = {"warm_vector": str(vec)}
                try:
                    if pool is not None:
                        raise WarmError("the instance has a stored pool (refused together with --warm-vectors)")
                    warm, ref_old = load_warm(inst, vec)
                    ref_base = base_ref(base, (fam, args.split, inst.name), args.warm_refs)
                    if not same(ref_old, ref_base):
                        raise WarmError(f"the warm vector {vec} re-verifies at {ref_old!r}, not at the ref_new "
                                        f"{ref_base!r} of the instance's reference row under {args.warm_refs!r}")
                except WarmError as exc:                 # an error row. The instance is not solved (never cold)
                    n_err += 1
                    row = {"family": fam, "split": args.split, "instance": inst.name, "ref_old": None,
                           "ref_new": None, "dual_bound": None, "status": "error", "scip_status": None,
                           "warm_accepted": None, "improved": False, "obj_sign": int(inst.meta.get("obj_sign", 1)),
                           "time_limit": float(args.time_limit), "wall": None, "n_nodes": None, "host": host,
                           **extra, "error": str(exc)}
                    fh.write(json.dumps(row) + "\n")
                    fh.flush()
                    print(f"  {fam} {inst.name}: ERROR, not solved: {exc}", file=sys.stderr, flush=True)
                    continue
            elif pool is not None and pool.X.shape[0]:
                ib = int(np.argmin(pool.objs))
                ref_old, warm = float(pool.objs[ib]), np.asarray(pool.X[ib], dtype=np.float64)
            solver = SCIPSolver(inst, SCIPSettings(threads=1, seed=int(args.seed)))
            try:
                res = solver.solve(float(args.time_limit), warm=warm)
            finally:
                solver.close()
            cands = [v for v in (ref_old, None if res.obj is None else float(res.obj)) if v is not None]
            new = min(cands) if cands else None
            x_best = None
            if res.obj is not None and (ref_old is None or float(res.obj) <= ref_old):
                x_best = np.asarray(res.x, dtype=np.float64)
            elif warm is not None:
                x_best = warm
            if x_best is not None:                       # re-verified before it is written
                ok, info = inst.verify(x_best)
                if ok:
                    tmp = vec_dir / f".tmp-{fam}__{inst.name}.npz"
                    np.savez_compressed(tmp, x=x_best.astype(np.float32 if inst.is_pure_ip else np.float64),
                                        objective=float(info["objective"]))
                    tmp.replace(vec_dir / f"{fam}__{inst.name}.npz")
            row = {"family": fam, "split": args.split, "instance": inst.name, "ref_old": ref_old,
                   "ref_new": new, "dual_bound": float(res.dual_bound), "status": res.status,
                   "scip_status": res.scip_status, "warm_accepted": res.warm_accepted,
                   "improved": bool(ref_old is not None and new is not None
                                    and new < ref_old - 1e-9 * max(1.0, abs(ref_old))),
                   "obj_sign": int(inst.meta.get("obj_sign", 1)),
                   "time_limit": float(args.time_limit), "wall": float(res.wall), "n_nodes": int(res.n_nodes),
                   "host": host, **extra}
            fh.write(json.dumps(row) + "\n")
            fh.flush()
            print(f"  {fam} {inst.name}: ref {new} ({res.status}, dual {res.dual_bound:.3f}, {res.wall:.0f} s)",
                  flush=True)
    print(f"[refs] wrote {out}" + (f" with {n_err} error row(s): exit 1" if n_err else ""))
    return 1 if n_err else 0


if __name__ == "__main__":
    raise SystemExit(main())
