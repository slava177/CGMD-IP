#!/usr/bin/env python
"""Generate the six test sets (no pools) with scripts/gen_data.py and merge their manifests.

Sets (family, preset, n_train, n_val). The counts fix the seed ranges, so each test set is disjoint from the
training / validation instances generated with 800 / 100 / 100 at preset `zeng`:
    SC(2000) setcover/zeng, CA auction/zeng, CF facility/zeng, IS indset/zeng   (800, 100)
    SC(3000) setcover/sc3000, SC(4000) setcover/sc4000                           (0, 100): larger sizes
With --n-shards > 1 the six sets are dealt round-robin over the shards and merging is left to a later --merge-only
call.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SPECS = [("setcover", "zeng", 800, 100), ("auction", "zeng", 800, 100), ("facility", "zeng", 800, 100),
         ("indset", "zeng", 800, 100), ("setcover", "sc3000", 0, 100), ("setcover", "sc4000", 0, 100)]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dst", default="data/ecole_test")
    ap.add_argument("--n-test", type=int, default=100)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--n-shards", type=int, default=1)
    ap.add_argument("--merge-only", action="store_true")
    args = ap.parse_args()
    gd = [sys.executable, str(ROOT / "scripts" / "gen_data.py"), "--dst", args.dst]
    rc = 0
    if not args.merge_only:
        for k, (fam, preset, nt, nv) in enumerate(SPECS):
            if k % args.n_shards != args.shard:
                continue
            rc |= subprocess.call(gd + ["--family", fam, "--preset", preset, "--n-train", str(nt), "--n-val", str(nv),
                                        "--n-test", str(args.n_test), "--splits", "test", "--no-harvest"])
    if args.merge_only or args.n_shards == 1:
        for fam, preset, _, _ in SPECS:
            rc |= subprocess.call(gd + ["--merge", "--family", fam, "--preset", preset])
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
