#!/usr/bin/env python
"""K complete reverse chains per instance (the CGMD-IP sampler) under one or more sampler variants.

A chain starts from full mask with no cutoff, no incumbent and no solver
(`cgmde.eval.run.decode_samples`). Chain ``i`` of an instance draws from ``default_rng([seed, i])``.
On CPU with one thread (``--threads 1``) a chain is a deterministic function of its seed as long as
its time guard never binds. On a GPU it is not guaranteed bit-reproducible (the forward pass sums
with CUDA ``index_add``).

Each ``--spec FAMILY:DATA:CKPT`` adds that family's ``--split`` with the checkpoint that decodes it.
Each family is sharded on its own (instance i goes to shard i % n_shards), so every shard gets the
same mix of cheap and expensive families. Each ``--variant NAME KEY=VALUE ...`` is one sampler,
given as ``controller.`` overrides on the checkpoint's stored configuration. A checkpoint stores the
training-time defaults, so pass the sampler explicitly (the FROZEN list of README.md).

Rows go to ``<out>_shard<S>.jsonl``, one per (instance, variant), with a ``samples`` block: the K
objectives (``None`` for a chain without a verified solution), feasibility counts, timers and the
sampling configuration's hash. ``scripts/paired_chains.py`` computes gaps from these rows.

``--split`` defaults to test, which needs ``--allow-test`` as well (a guard against reading the
test split by accident). A split or family must be one directory name.

``--save-vectors`` also writes the K sample vectors of every row to ``<out>_shard<S>.vectors.npz``
next to the shard (layout: `cgmde.eval.vectors`) for ``scripts/complete_sol.py``, and each row then
carries ``vectors = {file, key}``. ``--save-drafts`` (implies ``--save-vectors``) also stores each
chain's UNVERIFIED draft as ``u_<line>`` in the same sidecar (the verified solution where there is
one, else the chain's last full proposed assignment), for ``scripts/complete_sol.py --drafts``. The
chains, ``samples`` and ``x_<line>`` are the same either way.

``--independent-chains`` drops the prediction cache before every chain, so each chain pays for its
own forward passes and ``seconds_per_sample`` is the cost of one chain run alone. The objectives are
unchanged (exactly on CPU, and on a GPU as far as its forward pass is deterministic). Each block then
carries ``independent_chains: true``.

``--first-instance K`` skips the first K instances of every family (slice [K : K + max-instances]).

Example:
  sample_chains.py --split val --spec setcover_zeng:data/ecole_l1k:checkpoints/setcover_s0.pt \\
      --variant frozen $FROZEN --k 30 --seed 0 --device cpu --threads 1 --out results/val/sc
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def network_of(model) -> dict:
    """The network of a loaded checkpoint, as every row records it: the encoder, its width and rounds, the
    weight sets of the rounds (``gated_blocks`` of the gated encoder when tied, else one per round) and the
    parameter count."""
    c = model.cfg
    enc = str(getattr(c, "encoder", "gnn"))
    blocks = int(getattr(c, "gated_blocks", 0) or 0)
    return {"encoder": enc, "width": int(c.hidden), "rounds": int(c.layers),
            "weight_sets": blocks if (enc == "gated" and blocks) else int(c.layers), "params": int(model.n_params())}


def instance_indices(n: int, first: int = 0, max_instances: int | None = None) -> list[int]:
    """Indices ``[first : first + max_instances]`` of `n` instances (to the end when max is falsy, so
    ``--max-instances 0`` means all)."""
    idx = list(range(n))[first:]
    return idx[:max_instances] if max_instances else idx


def split_guard_error(split: str, families: list[str], allow_test: bool) -> str | None:
    """Why the run may not read `split`, or ``None``: a split or family must be one directory name
    (`Dataset` reads ``<root>/<family>/<split>``), and ``--split test`` needs ``--allow-test``."""
    paths = [x for x in [split, *families] if not x or "/" in x or x in (".", "..")]
    if paths:
        return f"a split or family must be one directory name, got a path: {paths}"
    if split == "test" and not allow_test:
        return "--split test reads the test split: pass --allow-test as well, or name another split"
    return None


def foreign_row_keys(shard: Path, mine: set) -> list:
    """(family, ckpt, variant) triples already in `shard` that this run would NOT rewrite.

    A shard is rewritten from scratch, so rows of the same triples are fair to replace. Rows of other
    triples belong to another run that used the same --out prefix, and are refused unless
    --overwrite is given."""
    if not shard.exists() or shard.stat().st_size == 0:
        return []
    keys = []
    with shard.open() as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            key = (r.get("family"), r.get("ckpt"), r.get("variant"))
            if key not in mine and key not in keys:
                keys.append(key)
    return keys


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--spec", action="append", default=[], required=True, metavar="FAMILY:DATA:CKPT")
    ap.add_argument("--split", default="test")
    ap.add_argument("--allow-test", action="store_true", help="permit --split test")
    ap.add_argument("--variant", nargs="+", action="append", default=[], required=True,
                    metavar="NAME KEY=VALUE", help="NAME then dotted overrides under controller. (repeatable)")
    ap.add_argument("--k", type=int, default=8, help="chains per instance")
    ap.add_argument("--seed", type=int, default=0, help="decode seed")
    ap.add_argument("--per-sample-budget", type=float, default=1800.0,
                    help="time guard (s) per chain. It should never bind, or the chain is no longer a "
                         "deterministic function of its seed. The row records whether it did")
    ap.add_argument("--max-instances", type=int, default=None, help="per family")
    ap.add_argument("--first-instance", type=int, default=0, metavar="K",
                    help="skip the first K instances of every family (slice [K : K + max])")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--threads", type=int, default=0, help="torch CPU threads (0 = leave as is)")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--n-shards", type=int, default=1)
    ap.add_argument("--out", required=True, help="output prefix ('_shard<K>.jsonl' is appended)")
    ap.add_argument("--save-vectors", action="store_true",
                    help="also write every row's K sample vectors to '<out>_shard<K>.vectors.npz'")
    ap.add_argument("--overwrite", action="store_true",
                    help="replace a shard that holds rows of OTHER (family, ckpt, variant) triples. "
                         "Without it such a shard is refused (a re-run of the same triples never is)")
    ap.add_argument("--independent-chains", action="store_true",
                    help="reset the prediction cache before every chain (clean per-chain cost)")
    ap.add_argument("--save-drafts", action="store_true",
                    help="also store every chain's unverified draft (u_<line>) in the sidecar "
                         "(implies --save-vectors)")
    args = ap.parse_args()
    if args.save_drafts:
        args.save_vectors = True
    if args.first_instance < 0:
        ap.error("--first-instance must be >= 0")
    refusal = split_guard_error(args.split, [s.split(":", 1)[0] for s in args.spec], args.allow_test)
    if refusal:
        ap.error(refusal)

    import torch

    from cgmde.config import apply_overrides
    from cgmde.data.dataset import Dataset
    from cgmde.eval.run import decode_samples, sampling_config
    from cgmde.eval.vectors import append_drafts, append_vectors, sidecar_path
    from cgmde.features import build_static, root_lp
    from cgmde.train.train import load_checkpoint
    from cgmde.utils.warmup import warmup

    if args.threads > 0:
        torch.set_num_threads(int(args.threads))
    variants = []
    for spec in args.variant:
        name, over = spec[0], spec[1:]
        for item in over:
            if not item.split("=", 1)[0].startswith("controller."):
                ap.error(f"--variant {name}: override {item!r} must start with controller.")
        variants.append((name, over))
    if len({v[0] for v in variants}) != len(variants):
        ap.error("variant names must be unique")

    specs = []
    for s in args.spec:
        parts = s.split(":")
        if len(parts) != 3:
            ap.error(f"--spec expects FAMILY:DATA:CKPT, got {s!r}")
        specs.append(tuple(parts))
    # each family sharded on its own, so every shard gets the same family mix
    per_family = []
    for fam, data, ckpt in specs:
        n = len(Dataset(data, fam, args.split))
        idx = instance_indices(n, args.first_instance, args.max_instances)
        per_family.append([(fam, data, ckpt, i) for i in idx])
    work = [w for g in per_family for w in g]
    mine = [w for g in per_family for j, w in enumerate(g) if j % args.n_shards == args.shard]
    print(f"[chains] {len(work)} (family, instance) items, shard {args.shard}/{args.n_shards}: "
          f"{len(mine)}; variants {[v[0] for v in variants]}; k={args.k}; device={args.device}",
          flush=True)

    out = Path(f"{args.out}_shard{args.shard}.jsonl")
    out.parent.mkdir(parents=True, exist_ok=True)
    foreign = foreign_row_keys(out, {(fam, ckpt, name) for fam, _d, ckpt, _i in mine for name, _o in variants})
    if foreign and not args.overwrite:
        print(f"[chains] REFUSED: {out} already holds rows of other (family, ckpt, variant) triples, e.g. "
              f"{foreign[:3]}; use another --out prefix, or --overwrite to replace them", file=sys.stderr)
        return 2
    vec_path = sidecar_path(out)
    if args.save_vectors and vec_path.exists():
        vec_path.unlink()                       # the shard is rewritten from scratch, so is its sidecar
    import socket
    # the hardware of every row: GPU model, or None on CPU
    gpu_name = (torch.cuda.get_device_name(0) if str(args.device).startswith("cuda") and torch.cuda.is_available()
                else None)
    host = socket.gethostname()
    loaded: dict[str, tuple] = {}
    n_lines = 0
    with out.open("w") as fh:
        for fam, data, ckpt, i in mine:
            if ckpt not in loaded:
                model, cfg, _fc, meta = load_checkpoint(ckpt, args.device)
                model.eval()
                warmup(device=args.device, model=model)
                vcfgs = {}
                for name, over in variants:
                    vcfg = apply_overrides(cfg, over)
                    vcfg.validate()
                    vcfgs[name] = vcfg
                loaded[ckpt] = (model, cfg, vcfgs, meta, network_of(model))
            model, cfg, vcfgs, meta, network = loaded[ckpt]
            inst, pool = Dataset(data, fam, args.split).load(i)
            reference = None
            if pool is not None and pool.X.shape[0]:
                reference = {"ref_obj": float(pool.objs.min())}
            feat_cfg = cfg.model.feature_config()
            lp_root = root_lp(inst) if feat_cfg.lp_features else None
            static = build_static(inst, feat_cfg, *(lp_root or (None, None, None)))
            for name, over in variants:
                t0 = time.perf_counter()
                smp = decode_samples(inst, args.k, model=model, cfg=vcfgs[name], device=args.device,
                                     static=static, lp_root=lp_root, seed=args.seed,
                                     per_sample_budget_s=args.per_sample_budget,
                                     independent_chains=bool(args.independent_chains),
                                     **({"return_vectors": True} if args.save_vectors else {}),
                                     **({"return_drafts": True} if args.save_drafts else {}))
                row = {"family": fam, "ckpt": ckpt, "instance": inst.name, "n": inst.n, "m": inst.m,
                       "n_tokens": inst.tokens().n_tokens, "variant": name, "overrides": over,
                       "config_hash": sampling_config(vcfgs[name]).config_hash(),
                       "seed": args.seed, "device": args.device, "reference": reference,
                       "per_sample_budget_s": args.per_sample_budget, "split": args.split,
                       # the checkpoint's own record: its training step and seed
                       "ckpt_step": meta.get("step"), "ckpt_seed": meta.get("seed"), "gpu": gpu_name, "host": host,
                       "network": network,
                       "samples": smp}
                if args.save_vectors:
                    X = smp.pop("vectors")
                    key = append_vectors(vec_path, n_lines, X, {
                        "family": fam, "instance": inst.name, "variant": name, "ckpt": ckpt,
                        "config_hash": row["config_hash"], "seed": args.seed,
                        "objectives": smp["objectives"]})
                    row["vectors"] = {"file": vec_path.name, "key": key}
                    if args.save_drafts:
                        row["vectors"]["drafts_key"] = append_drafts(vec_path, n_lines, smp.pop("drafts"))
                fh.write(json.dumps(row) + "\n")
                fh.flush()
                n_lines += 1
                print(f"  {fam} {inst.name} {name:<10} feasible {smp['n_feasible']}/{args.k} "
                      f"complete {smp['n_complete_decodes']} best {smp['best_objective']} "
                      f"({time.perf_counter() - t0:.0f} s)", flush=True)
    print(f"[chains] wrote {out}" + (f" and {vec_path}" if args.save_vectors else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main())
