#!/usr/bin/env python
"""Generate Ecole instances and harvest verified SCIP solution pools into the dataset format.

Instances are draws of the Ecole 0.8.2 generators (cgmde/generators/ecole_gen.py). Splits are by instance
identity: seeds are derived deterministically from the tag ``ecole082/<family>/<preset>`` with sha256 (never
Python's salted hash) and partitioned into disjoint ranges -- train = base + [0, n_train), val = base +
[n_train, n_train + n_val), test = the next n_test -- so a split can be generated in a separate job (or root) and
still be the same instances, provided the same counts are passed. Sharding is round-robin over the instance list. Each
shard writes its instances and a manifest FRAGMENT (``<dst>/_fragments/<family>_<preset>_<shard>.json``). ``--merge``
folds fragments into ``manifest.json``. Pools are harvested with ``cgmde.data.pool.harvest_pool`` unless
``--no-harvest`` (instances with empty pools: the test splits, whose references come from scripts/reference_scip.py).

The labels of the training and validation splits: ``--pool-size 50 --time-limit 1000 --perturb-rounds 4 --extra-seeds 2``
(single-thread SCIP: the main solve gets half the budget and the six secondary solves share the rest).

Examples
  gen_data.py --family setcover --preset zeng --dst data/ecole_l1k --n-train 800 --n-val 100 --n-test 100 \\
      --splits train val --pool-size 50 --time-limit 1000 --shard 0 --n-shards 40
  gen_data.py --family setcover --preset zeng --dst data/ecole_test --n-train 800 --n-val 100 --n-test 100 \\
      --splits test --no-harvest
  gen_data.py --merge --dst data/ecole_l1k --family setcover --preset zeng
"""
from __future__ import annotations

import argparse
import hashlib
import json
import socket
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from cgmde.data import dataset as ds  # noqa: E402
from cgmde.generators import ecole_gen as EG  # noqa: E402

SPLITS = ("train", "val", "test")


def seed_base(tag: str) -> int:
    """Deterministic 30-bit seed base for a family/preset tag."""
    return int.from_bytes(hashlib.sha256(tag.encode()).digest()[:4], "little") % (1 << 30)


def plan(args) -> tuple[str, dict, list[tuple[str, int, str]]]:
    """Return (family_key, generator record, [(split, seed, name)]) over ALL splits (sharding / --splits filter later)."""
    tag = f"ecole082/{args.family}/{args.preset}"
    fam_key = f"{args.family}_{args.preset}"
    overrides = json.loads(args.overrides) if args.overrides else {}
    gen = {"kind": "ecole", "family": args.family, "preset": args.preset, "overrides": overrides,
           "parameters": EG.preset_params(args.family, args.preset, **overrides)}
    base = args.seed_base if args.seed_base is not None else seed_base(tag)
    counts = {"train": args.n_train, "val": args.n_val, "test": args.n_test}
    items, off = [], 0
    for split in SPLITS:
        for i in range(counts[split]):
            seed = base + off + i
            items.append((split, seed, f"{fam_key}_{split}_{seed}"))
        off += counts[split]
    gen["seed_base"] = base
    gen["counts"] = counts
    return fam_key, gen, items


def make_instance(gen: dict, seed: int, name: str):
    inst = EG.sample(gen["family"], seed, gen["preset"], **gen.get("overrides", {}))
    inst.name = name
    inst.meta = dict(inst.meta or {})
    inst.meta.update({"dataset_seed": int(seed)})
    return inst


def harvest(inst, args, seed: int):
    from cgmde.data.pool import harvest_pool
    from cgmde.solver.scip import SCIPSettings
    rng = np.random.default_rng(seed)
    return harvest_pool(inst, n_target=args.pool_size, time_limit=args.time_limit, rng=rng,
                        settings=SCIPSettings(seed=int(seed % 100000), threads=1),
                        perturb_rounds=args.perturb_rounds, extra_seeds=args.extra_seeds,
                        quality_tol=args.quality_tol)


def merge_fragments(dst: Path, fam_key: str) -> dict:
    frag_dir = dst / "_fragments"
    frags = sorted(frag_dir.glob(f"{fam_key}_*.json")) if frag_dir.exists() else []
    manifest = None
    for fp in frags:
        fr = json.loads(fp.read_text())
        for split, entry in fr["splits"].items():
            manifest = ds.update_manifest(dst, fam_key, split=split, names=entry["names"],
                                          seeds=entry["seeds"], generator=fr["generator"],
                                          harvest=fr["harvest"], extra=entry.get("extra"))
    print(f"[merge] {fam_key}: merged {len(frags)} fragment(s) into {dst / 'manifest.json'}")
    return manifest or {}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--family", required=True, choices=EG.FAMILIES)
    ap.add_argument("--preset", default="zeng", help=f"one of {tuple(EG.PRESETS)}")
    ap.add_argument("--overrides", default="", help="JSON dict of generator overrides")
    ap.add_argument("--dst", required=True)
    ap.add_argument("--n-train", type=int, default=800)
    ap.add_argument("--n-val", type=int, default=100)
    ap.add_argument("--n-test", type=int, default=100)
    ap.add_argument("--seed-base", type=int, default=None, help="override the deterministic seed base")
    ap.add_argument("--pool-size", type=int, default=50)
    ap.add_argument("--time-limit", type=float, default=1000.0, help="total SCIP seconds per instance")
    ap.add_argument("--perturb-rounds", type=int, default=4)
    ap.add_argument("--extra-seeds", type=int, default=2)
    ap.add_argument("--quality-tol", type=float, default=None)
    ap.add_argument("--no-harvest", action="store_true", help="write instances with empty pools")
    ap.add_argument("--splits", nargs="+", default=list(SPLITS))
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--n-shards", type=int, default=1)
    ap.add_argument("--out", default=None, help="marker path prefix (a '.done' file is written at the end)")
    ap.add_argument("--merge", action="store_true", help="only merge manifest fragments")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    dst = Path(args.dst)
    dst.mkdir(parents=True, exist_ok=True)
    fam_key, gen, items = plan(args)
    if args.merge:
        merge_fragments(dst, fam_key)
        return 0

    mine = [it for i, it in enumerate(items) if i % args.n_shards == args.shard and it[0] in args.splits]
    harvest_cfg = {"pool_size": args.pool_size, "time_limit": args.time_limit,
                   "perturb_rounds": args.perturb_rounds, "extra_seeds": args.extra_seeds,
                   "quality_tol": args.quality_tol, "harvested": not args.no_harvest, "threads": 1}
    print(f"[gen] {fam_key}: {len(mine)}/{len(items)} instances in shard {args.shard}/{args.n_shards} on "
          f"{socket.gethostname()}; generator={gen}; harvest={harvest_cfg}; versions={EG.ecole_versions()}",
          flush=True)
    frag = {"generator": gen, "harvest": harvest_cfg, "splits": {}}
    t0 = time.perf_counter()
    n_done = n_err = 0
    for split, seed, name in mine:
        ip = ds.instance_path(dst, fam_key, split, name)
        if ip.exists() and not args.overwrite:
            entry = frag["splits"].setdefault(split, {"names": [], "seeds": [], "extra": {}})
            entry["names"].append(name); entry["seeds"].append(int(seed))
            n_done += 1
            continue
        try:
            t1 = time.perf_counter()
            inst = make_instance(gen, seed, name)
            pool = None if args.no_harvest else harvest(inst, args, seed)
            ds.write_instance(dst, fam_key, split, inst, pool, overwrite=True)
            entry = frag["splits"].setdefault(split, {"names": [], "seeds": [], "extra": {}})
            entry["names"].append(name); entry["seeds"].append(int(seed))
            n_done += 1
            psz = 0 if pool is None else int(pool.X.shape[0])
            best = None if (pool is None or psz == 0) else float(pool.objs.min())
            status = None if pool is None else pool.ref_status
            print(f"  {name}: n={inst.n} m={inst.m} pool={psz} best={best} status={status} "
                  f"({time.perf_counter() - t1:.1f}s)", flush=True)
        except Exception as e:  # keep the sweep alive. Record the failure
            n_err += 1
            print(f"  [ERR] {name}: {type(e).__name__}: {e}", flush=True)
    frag_dir = dst / "_fragments"
    frag_dir.mkdir(exist_ok=True)
    (frag_dir / f"{fam_key}_{args.shard}.json").write_text(json.dumps(ds.json_safe(frag), indent=1))
    print(f"[gen] shard {args.shard}: {n_done} written, {n_err} errors, "
          f"{(time.perf_counter() - t0) / 60:.1f} min", flush=True)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(f"{args.out}_shard{args.shard}.done").write_text(json.dumps({"n_done": n_done, "n_err": n_err}))
    return 0 if n_err == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
