#!/usr/bin/env python
"""CGMD-IP + TR on a dataset split: a timed trust-region search around a chain sample per instance.

Each run is one or more variants of the arm ``chain_trust_region`` (`cgmde.eval.run`):

    --variant NAME chain_trust_region KEY=VALUE ...

``controller.`` overrides set the chain's sampler (pass the FROZEN list of README.md: a checkpoint
stores the training-time defaults), and ``tr.`` overrides set the trust region
(`cgmde.search.trust_region.TrustRegionParams`: preset, units, k0, k1, delta, emphasis, release,
chain_samples, chain_share, chain_cap). Every variant of an instance runs in the same process on the
same static features. Rows go to ``<out>_shard<K>.jsonl``, one per (instance, variant, budget, seed).
Each carries ``config_hash`` = ``tr-v1-<12 hex>`` over the sampler and the parameters.

Example (set cover, one shard of four):
  FROZEN="controller.lp_witness_min_fixed_frac=1.0 ..."      # see README.md
  evaluate.py --data data/ecole_test --family setcover_sc3000 --split test --allow-test \\
      --ckpt checkpoints/setcover_s0.pt --budgets 1000 --seeds 0 --train-seed 0 --device cuda \\
      --warm-forward --charge-init --shard 0 --n-shards 4 --out results/tr/sc3000 \\
      --variant tr chain_trust_region $FROZEN tr.emphasis=default \\
          tr.units=frac tr.k0=0.5 tr.k1=0.01 tr.delta=0

``--split test`` needs ``--allow-test``, a guard against reading the test split by accident. A split
or family must be one directory name.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from cgmde.eval.run import evaluate_dataset, tr_config_hash  # noqa: E402
from cgmde.search.trust_region import TR_BASES, TrustRegionParams  # noqa: E402
from cgmde.utils.warmup import warmup  # noqa: E402

#: Which override prefixes a --variant of each base may carry: the chain's sampler and the region.
VARIANT_PREFIXES = {"chain_trust_region": ("controller.", "tr.")}


def split_guard_error(split: str, families: list[str], allow_test: bool) -> str | None:
    """Why the run may not read `split`, or ``None``: a split or family must be one directory name,
    and ``--split test`` needs ``--allow-test``."""
    paths = [x for x in [split, *families] if not x or "/" in x or x in (".", "..")]
    if paths:
        return f"a split or family must be one directory name, got a path: {paths}"
    if split == "test" and not allow_test:
        return "--split test reads the test split: pass --allow-test as well, or name another split"
    return None


# --------------------------------------------------------------------------- variants
def check_variants(variant_args: list[list[str]]) -> tuple[list, dict]:
    """Validate the --variant specs WITHOUT a checkpoint.

    Returns ``(specs, arm_params)``: ``specs`` is a list of ``(name, base, cfg_items, all_items)``
    (``cfg_items`` the controller. overrides, ``all_items`` every item, the ``tr.`` ones included, as
    recorded in the row's ``overrides``), ``arm_params`` maps every variant name to its validated
    `TrustRegionParams`. Raises ``ValueError`` with the message for ``ap.error``.
    """
    from cgmde.config import apply_overrides

    specs, arm_params = [], {}
    for spec in variant_args:
        if len(spec) < 2:
            raise ValueError(f"--variant needs NAME BASE_ARM [KEY=VALUE ...], got {spec!r}")
        name, base, over = spec[0], spec[1], list(spec[2:])
        if base not in VARIANT_PREFIXES:
            raise ValueError(f"--variant {name}: base arm must be one of {', '.join(TR_BASES)}, got {base!r}")
        if name in TR_BASES:
            raise ValueError(f"--variant {name}: name is a base arm; choose a distinct variant name")
        if name in [v[0] for v in specs]:
            raise ValueError(f"--variant {name}: name already used")
        allowed = VARIANT_PREFIXES[base]
        for item in over:
            if not item.split("=", 1)[0].startswith(allowed):
                raise ValueError(f"--variant {name}: override {item!r} must start with "
                                 f"{' or '.join(allowed)} for base {base}")
        tr_items = [i[3:] for i in over if i.startswith("tr.")]
        cfg_items = [i for i in over if not i.startswith("tr.")]
        try:
            params = apply_overrides(TrustRegionParams(), tr_items)
            params.validate(base)
        except ValueError as exc:
            raise ValueError(f"--variant {name}: {exc}") from None
        arm_params[name] = params
        specs.append((name, base, cfg_items, over))
    return specs, arm_params


def build_variants(specs: list, cfg, arm_params: dict) -> tuple[dict, list[str]]:
    """``variants`` for `evaluate_dataset` from checked specs. Returns ``(variants, messages)``.

    Each variant's configuration is the checkpoint config with its own controller. items applied and
    validated. Its row ``overrides`` are every item of the variant (``tr.`` ones included). Raises
    ``ValueError``.
    """
    from cgmde.config import apply_overrides

    variants, msgs = {}, []
    for name, base, cfg_items, over in specs:
        try:
            vcfg = apply_overrides(cfg, cfg_items)
            vcfg.validate()
        except (ValueError, AssertionError) as exc:
            raise ValueError(f"--variant {name}: {exc or 'validate() failed for ' + str(over)}") from None
        variants[name] = (base, vcfg, list(over))
        eff = tr_config_hash(base, vcfg, arm_params[name])
        msgs.append(f"[eval] variant {name} = {base} {' '.join(over)} -> rows carry config {eff}")
    return variants, msgs


# --------------------------------------------------------------------------- the CLI
def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True)
    ap.add_argument("--family", required=True)
    ap.add_argument("--split", default="test", help="the split (default test, which needs --allow-test)")
    ap.add_argument("--allow-test", action="store_true", help="permit --split test")
    ap.add_argument("--ckpt", required=True, help="the denoiser checkpoint")
    ap.add_argument("--variant", nargs="+", action="append", default=[], required=True,
                    metavar="NAME BASE_ARM KEY=VALUE",
                    help="a named variant: NAME, the base arm chain_trust_region, then controller. overrides "
                         "(the chain's sampler) and tr. parameters. Repeatable. Rows carry arm=NAME, "
                         "base_arm=chain_trust_region, the overrides and the variant's own config_hash")
    ap.add_argument("--budgets", nargs="+", type=float, default=[1000.0], help="seconds per instance")
    ap.add_argument("--seeds", nargs="+", type=int, default=[0], help="decode seeds")
    ap.add_argument("--train-seed", type=int, default=0, help="recorded in the rows")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--max-instances", type=int, default=None)
    ap.add_argument("--first-instance", type=int, default=0, metavar="K",
                    help="skip the split's first K instances (shards and --max-instances apply to the rest)")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--n-shards", type=int, default=1)
    ap.add_argument("--warm-forward", action="store_true",
                    help="one model forward pass on the first instance's fully masked state outside every "
                         "arm's clock (the first forward pass of a process pays for kernel loading)")
    ap.add_argument("--charge-init", action="store_true",
                    help="charge the per-instance root LP and static features (t_init_shared) to the arm's "
                         "budget")
    ap.add_argument("--out", required=True, help="output prefix ('_shard<K>.jsonl' is appended)")
    return ap


def main(argv: list[str] | None = None) -> int:
    ap = build_parser()
    args = ap.parse_args(argv)
    if args.first_instance < 0:
        ap.error("--first-instance must be >= 0")
    if args.n_shards < 1 or not (0 <= args.shard < args.n_shards):
        ap.error(f"--shard must lie in [0, --n-shards), got {args.shard} of {args.n_shards}")
    why = split_guard_error(str(args.split), [str(args.family)], bool(args.allow_test))
    if why:
        ap.error(why)
    try:
        variant_specs, arm_params = check_variants(args.variant)
    except ValueError as exc:
        ap.error(str(exc))
    for name, _base, cfg_items, _over in variant_specs:
        if not cfg_items:
            print(f"[eval] WARNING --variant {name}: no controller.* overrides, so the chain runs the sampler "
                  f"stored in the checkpoint. Pass the FROZEN list of README.md for the CGMD-IP sampler.")
    arms = [v[0] for v in variant_specs]

    device = args.device
    if device == "auto":
        try:
            import torch
            device = "cuda" if torch.cuda.is_available() else "cpu"
        except Exception:                                   # noqa: BLE001 - no torch means CPU
            device = "cpu"

    from cgmde.train.train import load_checkpoint
    model, cfg, _feat_cfg, meta = load_checkpoint(args.ckpt, device)
    model.eval()
    print(f"[eval] checkpoint {args.ckpt}: step {meta.get('step')}, seed {meta.get('seed')}, "
          f"config {meta.get('config_hash')}, device {device}")
    try:
        variants, msgs = build_variants(variant_specs, cfg, arm_params)
    except ValueError as exc:
        ap.error(str(exc))
    for m in msgs:
        print(m)
    if args.warm_forward or args.charge_init:
        print(f"[eval] timing: warm_forward={args.warm_forward} charge_init={args.charge_init}")

    # every backend with a first-call cost is primed BEFORE the first budgeted arm runs, so that cost is never
    # charged to whichever arm happens to go first (cgmde.utils.warmup)
    primed = warmup(device=device, model=model)
    print(f"[eval] warmed up: {', '.join(k for k, v in primed.items() if v) or 'nothing (already warm)'}")

    out = f"{args.out}_shard{args.shard}.jsonl"
    evaluate_dataset(args.data, args.family, args.split, arms, args.budgets, args.seeds,
                     out=out, model=model, cfg=cfg, device=device, train_seed=args.train_seed,
                     max_instances=args.max_instances, shard=args.shard, n_shards=args.n_shards,
                     variants=variants, arm_params=arm_params, warm_forward=args.warm_forward,
                     charge_init=args.charge_init, first_instance=args.first_instance)
    return 0


if __name__ == "__main__":
    sys.exit(main())
