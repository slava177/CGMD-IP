#!/usr/bin/env python
"""Train the proposal denoiser from an explicit experiment configuration.

The configuration is a YAML file in the format of `ExperimentConfig.save_yaml` (for
example configs/c2.yaml). Command-line overrides are applied to a COPY of that
configuration and the copy is re-hashed, so `config_hash` in the checkpoints, the logs
and every downstream result row always describes what actually ran. `--max-instances`
is not part of the configuration (it caps how many training instances of the dataset
are used). It is recorded in `run_meta.json` and in the
checkpoints' `extra`.

There are no environment-variable toggles: everything is a flag or a config field.

Examples
  train.py --config configs/c2.yaml --data data/ecole_l1k --families setcover_zeng \
      --out runs/setcover_zeng_c2_s0 --device cuda --seed 0 --log-every 200
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from cgmde.config import ExperimentConfig  # noqa: E402
from cgmde.utils.warmup import warmup  # noqa: E402


def load_config(spec: str) -> ExperimentConfig:
    """A path to a config YAML -> a fresh `ExperimentConfig`.

    Raises `FileNotFoundError` if `spec` is not an existing file.
    """
    path = Path(spec)
    if not path.exists():
        raise FileNotFoundError(f"--config {spec!r} is not an existing file")
    return ExperimentConfig.load_yaml(str(path))


def apply_overrides(cfg: ExperimentConfig, args: argparse.Namespace) -> tuple[ExperimentConfig, dict]:
    """Return `(copy of cfg with the CLI overrides applied, {field: value} actually changed)`.

    First the generic ``--set KEY=VALUE`` items (``args.set``, dotted paths into the
    ExperimentConfig, e.g. ``model.propagate_training_states=true``. Parsed by
    `cgmde.config.apply_overrides`, which rejects unknown keys and ill-typed values), in
    order. Changed values are reported under their dotted key. Then the `TrainConfig`
    flags (`device`, `seed`, `steps`, `val_every`, `grad_checkpoint`), which win over a
    ``--set`` of the same field. The copy is validated, so the caller can hash it
    directly. `cfg` itself is never modified.
    """
    over: dict[str, object] = {}
    items = list(getattr(args, "set", None) or [])
    if items:
        from cgmde.config import apply_overrides as _apply_kv
        before = cfg.to_dict()
        cfg = _apply_kv(cfg, items)
        after = cfg.to_dict()
        for item in items:
            key = item.partition("=")[0].strip()
            b, a = before, after
            for part in key.split("."):
                b, a = b[part], a[part]
            if a != b:
                over[key] = a
    flags: dict[str, object] = {}
    for name, value in (("device", args.device), ("seed", args.seed), ("steps", args.steps),
                        ("val_every", args.val_every),
                        ("grad_checkpoint", getattr(args, "grad_checkpoint", None))):
        if value is not None and value != getattr(cfg.train, name):
            flags[name] = value
    over.update(flags)
    new = cfg.replace(train=cfg.train.replace(**flags)) if flags else cfg.replace()
    new.validate()
    return new, over


def main(argv: list[str] | None = None) -> int:
    # InstanceRecord charges root_lp to a per-instance `lp_seconds`, which should not absorb
    # scipy's first-linprog cost. See cgmde/utils/warmup.py.
    warmup(torch_=False)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True, help="a path to a config YAML")
    ap.add_argument("--data", required=True, help="dataset root (<root>/<family>/<split>/...)")
    ap.add_argument("--families", nargs="+", required=True, help="one or more families, pooled instance-uniformly")
    ap.add_argument("--out", required=True, help="output directory (checkpoints and logs)")
    ap.add_argument("--device", default=None, choices=("auto", "cpu", "cuda"), help="overrides train.device")
    ap.add_argument("--seed", type=int, default=None, help="overrides train.seed")
    ap.add_argument("--steps", type=int, default=None, help="overrides train.steps")
    ap.add_argument("--val-every", type=int, default=None, help="overrides train.val_every")
    ap.add_argument("--grad-checkpoint", action="store_const", const=True, default=None,
                    help="sets train.grad_checkpoint: recompute the encoder's half-convolutions in "
                         "backward (less GPU memory, same loss and gradients)")
    ap.add_argument("--set", action="append", default=None, metavar="KEY=VALUE",
                    help="override any config field by its dotted path (repeatable), e.g. "
                         "--set model.propagate_training_states=true (applied before the flags above)")
    ap.add_argument("--workers", type=int, default=0,
                    help="build the training graphs in this many forked processes (0 = in-process). The "
                         "batch sequence, hence the trained model, is identical. Not part of the config")
    ap.add_argument("--max-instances", type=int, default=None,
                    help="cap on the number of TRAINING instances (not part of the config hash)")
    ap.add_argument("--log-every", type=int, default=50, help="step-log period (logs only)")
    ap.add_argument("--prefetch", type=int, default=2, help="background batch queue depth (0 = synchronous)")
    ap.add_argument("--threads", type=int, default=None, help="torch CPU thread count (default: torch's own)")
    ap.add_argument("--no-verify-pools", action="store_true",
                    help="trust the stored pools instead of re-verifying every member on load")
    ap.add_argument("--quiet", action="store_true", help="log warnings and errors only")
    args = ap.parse_args(argv)

    logging.basicConfig(level=logging.WARNING if args.quiet else logging.INFO,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    log = logging.getLogger("cgmde.scripts.train")

    cfg = load_config(args.config)
    cfg, over = apply_overrides(cfg, args)
    if over:
        log.info("config overrides %s; re-hashed to %s", over, cfg.config_hash())

    import torch  # noqa: PLC0415 - imported after argument parsing so --help stays fast
    if args.workers < 0:
        ap.error("--workers must be >= 0")
    if args.threads is not None:
        if args.threads < 1:
            ap.error("--threads must be >= 1")
        torch.set_num_threads(int(args.threads))

    from cgmde.train.train import train  # noqa: PLC0415

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    result = train(cfg, args.data, args.families, out, log=log, max_instances=args.max_instances,
                   log_every=args.log_every, prefetch=args.prefetch, verify_pools=not args.no_verify_pools,
                   workers=args.workers)
    print(json.dumps({"out_dir": result.out_dir, "steps_done": result.steps_done,
                      "config_hash": result.config_hash, "best_step": result.best_step,
                      "best_path": result.best_path, "last_path": result.last_path,
                      "n_params": result.n_params,
                      "wall_s": round(result.wall_s, 3)}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
