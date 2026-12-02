#!/usr/bin/env python
"""Gaps of K-sample chain groups against reference objectives, per family, with paired comparisons.

Reads K-sample rows (``scripts/sample_chains.py`` and ``scripts/complete_sol.py`` output) and groups
them per family by (checkpoint, variant). For every group it reports the feasibility and the
AGGREGATE gap. For every requested pair (A, B) of groups the PAIRED differences B - A over the
instances both groups have:

* per-instance gap  g_i = |mean feasible objective_i - ref_i| / max(|.|, |ref_i|)  (instances
  where either group has no feasible sample are left out. `n` says how many remain), difference
  mean +- SE (sd / sqrt(n)), and W/T/L counted for B (W: B's gap is lower by > 1e-12).
* aggregate gap  |mean obj - mean ref| / max(|mean obj|, |mean ref|) over ALL feasible samples
  of the group against the reference (the aggregation of Zeng et al., 2024), the difference
  B - A and its paired instance-bootstrap SE (the same resampled instances for both groups).
* `identical`: instances whose objective vectors are exactly equal in A and B.

``--gap signed`` replaces |o - ref| by (o - ref) in both gaps (minimisation form: negative when the
samples beat the reference), so beating a weak reference is credited instead of penalised. The
default ``--gap abs`` is the absolute form. Each group also reports ``below ref``, the instances
whose mean feasible objective is below the reference.

``--refs GLOB`` replaces every row's stored reference by the ``scripts/reference_scip.py`` sidecar
value (``ref_new``). Instances it does not cover keep the stored one and are counted in a warning.
Rows of the test splits carry no stored reference (they have no solution pools), so pass
``--refs`` for them.

Negative differences mean B is better. Rows are deduplicated by (family, instance, variant, ckpt,
config_hash, split, budget_s, seed): the LAST row seen is kept (files are read in sorted order, so
a re-run shard supersedes) and the replaced rows are counted as duplicates. A group with rows of
SEVERAL config hashes is split into one group per hash (labelled `variant@hash`), since rows of
different configurations must not be pooled. Rows of one instance with different decode seeds are
pooled (their objective vectors are concatenated).

Data splits are never pooled either. The split is a row's ``split`` field, else the ``_train_`` /
``_val_`` / ``_test_`` part of its instance name (else ``-``). Only where one (family, ckpt, variant,
config_hash) has rows of several splits (or several ``budget_s`` values) does the variant get a
suffix: ``variant[val]`` / ``variant[test]`` (and ``variant/<budget>s``). Every other group keeps
its plain name. A bare name (``--a`` / ``--b`` / ``--base``) that matches several suffixed groups
is rejected as ambiguous, and the error lists the suffixed names.

Groups are named `CKPT:VARIANT[@HASH]`. CKPT matches a row's checkpoint path when it equals it
or is a trailing path component of it (`setcover_s0.pt`, `checkpoints/setcover_s0.pt`), and the
split is at the LAST colon. A name that matches several groups of one family is an error.

Examples
  # the signed gap of every checkpoint and variant against the SCIP references
  paired_chains.py 'results/test/sc_shard*.jsonl' --gap signed --refs 'results/refs/t3600_shard*.jsonl'

  # every variant against `frozen`, for each checkpoint separately
  paired_chains.py 'results/test/sc_shard*.jsonl' --base frozen --gap signed --refs 'results/refs/t3600_shard*.jsonl'
"""
from __future__ import annotations

import argparse
import collections
import glob
import json
import math
import re
import sys
from pathlib import Path

import numpy as np


def abs_gap(o: float, ref: float) -> float:
    """|o - ref| / max(|o|, |ref|): the absolute gap of a (mean) objective against a reference."""
    return abs(o - ref) / max(abs(o), abs(ref), 1e-12)


def signed_gap(o: float, ref: float) -> float:
    """(o - ref) / max(|o|, |ref|) in minimisation form: negative when `o` beats the reference.

    The absolute value counts a mean objective BELOW a weak reference as a gap. The signed version
    credits it instead. Every objective is stored in minimisation form, so no sign flip is needed.
    """
    return (o - ref) / max(abs(o), abs(ref), 1e-12)


GAPS = {"abs": abs_gap, "signed": signed_gap}


# ---------------------------------------------------------------------------
_SPLIT_RE = re.compile(r"_(train|val|test)_")


def _split(r: dict) -> str:
    """The row's data split: its ``split`` field if present, else the ``_train_`` / ``_val_`` /
    ``_test_`` part of the instance name (the Ecole datasets name instances that way), else ``-``
    (instances whose names carry no split)."""
    if r.get("split"):
        return str(r["split"])
    m = _SPLIT_RE.search(str(r.get("instance", "")))
    return m.group(1) if m else "-"


def _variant_label(variant, split: str, budget, splits: set, budgets: set):
    """`variant` plus ``[split]`` when its group has several splits and ``/<budget>s`` when it has
    several budgets (no budget suffix for a row without ``budget_s``), unchanged otherwise."""
    out = variant
    if len(splits) > 1:
        out = f"{out}[{split}]"
    if len(budgets) > 1 and budget is not None:
        out = f"{out}/{float(budget):g}s"
    return out


def load_refs(patterns: list[str] | None) -> dict[str, float]:
    """``{instance: ref_new}`` from `scripts/reference_scip.py` sidecar rows (the last row per instance wins).

    The references that ``--refs`` substitutes for the rows' stored ``reference.ref_obj``. ``None`` or no
    pattern gives ``{}``.
    """
    out: dict[str, float] = {}
    for f in sorted({f for p in (patterns or []) for f in glob.glob(p)}):
        with open(f) as fh:
            for line in fh:
                if line.strip():
                    r = json.loads(line)
                    out[str(r["instance"])] = float(r["ref_new"])
    return out


def load_groups(patterns: list[str], refs: dict[str, float] | None = None) -> tuple[dict, dict]:
    """``({family: {(ckpt, variant, config_hash): {instance: rec}}}, info)``.

    With `refs` (`load_refs`), an instance's reference is ``refs[instance]`` instead of the rows'
    stored ``reference.ref_obj``. Instances missing from `refs` keep the stored one and are counted in
    ``info["refs_missing"]`` (so a partial sidecar is visible, never silent).

    ``rec`` = ``{"objs": [float|None ...], "ref": float|None, "sps": [...]}`` with the objective
    vectors of every decode seed concatenated in seed order. ``variant`` carries a ``[split]`` /
    ``/<budget>s`` suffix only where it disambiguates (module docstring). A duplicate row (same
    family, instance, variant, ckpt, config_hash, split, budget_s and seed) replaces the earlier one.
    """
    files = sorted({f for p in patterns for f in glob.glob(p)})
    n_rows = n_dup = n_nosamples = 0
    missing: set = set()
    # (family, ckpt, variant, hash) -> (split, budget_s) -> instance -> seed -> row
    per: dict = collections.defaultdict(lambda: collections.defaultdict(lambda: collections.defaultdict(dict)))
    for f in files:
        with open(f) as fh:
            for line in fh:
                if not line.strip():
                    continue
                r = json.loads(line)
                n_rows += 1
                s = r.get("samples")
                if not s:
                    n_nosamples += 1
                    continue
                variant = r.get("variant") or r.get("arm")
                ckpt = r.get("ckpt") or "-"
                h = s.get("config_hash") or r.get("config_hash")
                seed = r.get("seed", r.get("decode_seed"))
                by_seed = per[(r["family"], ckpt, variant, h)][(_split(r), r.get("budget_s"))][r["instance"]]
                if seed in by_seed:
                    n_dup += 1                          # keep the LAST row: a re-run shard supersedes
                by_seed[seed] = r
    groups: dict = collections.defaultdict(dict)
    for (fam, ckpt, variant, h), by_part in per.items():
        splits = {sp for sp, _b in by_part}
        budgets = {b for _sp, b in by_part}
        for (split, budget), by_inst in by_part.items():
            g = {}
            for inst, by_seed in by_inst.items():
                objs: list = []
                sps: list = []
                ref = None
                for seed in sorted(by_seed, key=lambda x: (x is None, x)):
                    r = by_seed[seed]
                    objs += list(r["samples"].get("objectives") or [])
                    if r["samples"].get("seconds_per_sample") is not None:
                        sps.append(float(r["samples"]["seconds_per_sample"]))
                    ref = (r.get("reference") or {}).get("ref_obj", ref)
                if refs:
                    if inst in refs:
                        ref = refs[inst]
                    else:
                        missing.add(inst)
                g[inst] = {"objs": objs, "ref": ref, "sps": sps}
            groups[fam][(ckpt, _variant_label(variant, split, budget, splits, budgets), h)] = g
    info = {"files": len(files), "rows": n_rows, "duplicates": n_dup, "without_samples": n_nosamples,
            "refs_missing": len(missing)}
    return groups, info


def labels(fam_groups: dict) -> dict:
    """Display label per group key: `ckpt:variant` with the checkpoint's last two path components
    (the full path where that is ambiguous), plus `@hash` where a (ckpt, variant) has several."""
    short = {c: "/".join(Path(c).parts[-2:]) for c, _v, _h in fam_groups}
    if len(set(short.values())) < len(short):
        short = {c: c for c in short}
    n = collections.Counter((c, v) for c, v, _h in fam_groups)
    return {k: f"{short[k[0]]}:{k[1]}" + (f"@{k[2]}" if n[(k[0], k[1])] > 1 else "") for k in fam_groups}


def match(spec: str, fam_groups: dict) -> tuple | None:
    """The one group of a family named by `CKPT:VARIANT[@HASH]` (None if none, ValueError if several).

    VARIANT must equal the group's variant, suffix included (``frozen[val]``). A bare
    VARIANT whose rows were split by data split or budget (module docstring) matches no group
    exactly and raises the ambiguity error with the suffixed names instead of returning None.
    """
    if ":" not in spec:
        raise ValueError(f"group {spec!r}: expected CKPT:VARIANT[@HASH]")
    ck, var = spec.rsplit(":", 1)
    var, _, h = var.partition("@")

    def hits_for(same) -> list:
        return [k for k in fam_groups
                if same(str(k[1])) and (not h or str(k[2]).startswith(h))
                and (k[0] == ck or k[0].endswith("/" + ck))]
    hits = hits_for(lambda v: v == var)
    if not hits:                                        # rows split by data split / budget
        hits = hits_for(lambda v: v.startswith((var + "[", var + "/")))
        if len(hits) == 1:
            hits = []                                   # a lone suffixed group is never named bare
    if len(hits) > 1:
        raise ValueError(f"group {spec!r} is ambiguous: {sorted(map(str, hits))}")
    return hits[0] if hits else None


# ---------------------------------------------------------------------------
def feasible(rec: dict) -> list[float]:
    return [float(o) for o in rec["objs"] if o is not None]


def below_ref(rec: dict) -> bool:
    """True when the instance's mean feasible objective is below its reference (the row's stored one, or
    the --refs value) by > 1e-9 relative, i.e. the samples beat the reference on average."""
    f = feasible(rec)
    if not f or rec["ref"] is None:
        return False
    ref = float(rec["ref"])
    return float(np.mean(f)) < ref - 1e-9 * max(1.0, abs(ref))


def group_stats(g: dict, gap: str = "abs") -> dict:
    fe = [len(feasible(r)) / len(r["objs"]) for r in g.values() if r["objs"]]
    fo = [o for r in g.values() for o in feasible(r)]
    sps = [x for r in g.values() for x in r["sps"]]
    return {"n_inst": len(g), "n_samples": sum(len(r["objs"]) for r in g.values()),
            "feasible": float(np.mean(fe)) if fe else float("nan"),
            "agg_gap": aggregate_gap(g.values(), gap),
            "mean_obj": float(np.mean(fo)) if fo else float("nan"),
            "s_per_sample": float(np.mean(sps)) if sps else float("nan"),
            "n_below_ref": int(sum(below_ref(r) for r in g.values()))}


def aggregate_gap(recs, gap: str = "abs") -> float:
    """The aggregate gap over every feasible sample of `recs` against the references
    (`gap` = ``abs``: `abs_gap`, ``signed``: `signed_gap`, negative when the samples beat it)."""
    o: list[float] = []
    b: list[float] = []
    for r in recs:
        if r["ref"] is None:
            continue
        f = feasible(r)
        o += f
        b += [float(r["ref"])] * len(f)
    return GAPS[gap](float(np.mean(o)), float(np.mean(b))) if o else float("nan")


def instance_gap(rec: dict, gap: str = "abs") -> float | None:
    f = feasible(rec)
    if not f or rec["ref"] is None:
        return None
    return GAPS[gap](float(np.mean(f)), float(rec["ref"]))


def paired(ga: dict, gb: dict, n_boot: int, rng: np.random.Generator, gap: str = "abs") -> dict:
    """Paired B - A statistics over the instances both groups have (see the module docstring)."""
    common = sorted(set(ga) & set(gb))
    d = []
    for i in common:
        za, zb = instance_gap(ga[i], gap), instance_gap(gb[i], gap)
        if za is not None and zb is not None:
            d.append(zb - za)
    d = np.asarray(d, dtype=np.float64)
    out: dict = {"n_common": len(common), "n": int(d.size)}
    if d.size:
        out["mean"] = float(d.mean())
        out["se"] = float(np.std(d, ddof=1) / math.sqrt(d.size)) if d.size > 1 else float("nan")
        out["w"] = int((d < -1e-12).sum())
        out["l"] = int((d > 1e-12).sum())
        out["t"] = int(d.size - out["w"] - out["l"])
    out["agg_a"] = aggregate_gap((ga[i] for i in common), gap)
    out["agg_b"] = aggregate_gap((gb[i] for i in common), gap)
    out["agg_diff"] = out["agg_b"] - out["agg_a"]
    if common and n_boot > 0:
        diffs = np.empty(n_boot)
        for j in range(n_boot):
            pick = [common[t] for t in rng.choice(len(common), len(common), replace=True)]
            diffs[j] = aggregate_gap((gb[i] for i in pick), gap) - aggregate_gap((ga[i] for i in pick), gap)
        diffs = diffs[np.isfinite(diffs)]
        out["agg_diff_boot_se"] = float(np.std(diffs, ddof=1)) if diffs.size > 1 else float("nan")
    out["identical"] = int(sum(ga[i]["objs"] == gb[i]["objs"] for i in common))
    return out


# ---------------------------------------------------------------------------
def pairs_for(fam_groups: dict, a: str | None, b: str | None, base: str | None) -> list[tuple]:
    """The (A, B) group-key pairs to compare in one family."""
    if a and b:
        ka, kb = match(a, fam_groups), match(b, fam_groups)
        return [(ka, kb)] if ka is not None and kb is not None else []
    if not base:
        return []
    out = []
    for ck in sorted({k[0] for k in fam_groups}):
        bases = [k for k in fam_groups if k[0] == ck and k[1] == base]
        split_up = [k for k in fam_groups if k[0] == ck and str(k[1]).startswith((base + "[", base + "/"))]
        if not bases and len(split_up) > 1:             # rows split by data split / budget
            raise ValueError(f"--base {base!r} is ambiguous: {sorted(map(str, split_up))}")
        if len(bases) != 1:
            continue
        out += [(bases[0], k) for k in sorted(fam_groups, key=lambda k: tuple(map(str, k)))
                if k[0] == ck and k != bases[0]]
    return out


def report(groups: dict, a: str | None, b: str | None, base: str | None, n_boot: int, seed: int,
           families: list[str] | None = None, gap: str = "abs", reference: str = "stored reference") -> tuple[str, dict]:
    rng = np.random.default_rng(seed)
    gname = "abs gap" if gap == "abs" else "signed gap"
    lines: list[str] = []
    js: dict = {}
    for fam in sorted(groups):
        if families and fam not in families:
            continue
        fg = groups[fam]
        lab = labels(fg)
        pairs = pairs_for(fg, a, b, base)
        show = sorted({k for p in pairs for k in p}, key=lambda k: lab[k]) if (a and b) else \
            sorted(fg, key=lambda k: lab[k])
        if not show:
            continue
        lines += [f"### {fam}", "",
                  f"| group | n_inst | samples | feasible | {gname} (aggregate) | mean obj | s/sample | "
                  "below ref |",
                  "|---|---|---|---|---|---|---|---|"]
        js[fam] = {"groups": {}, "pairs": []}
        for k in show:
            st = group_stats(fg[k], gap)
            js[fam]["groups"][lab[k]] = st
            lines.append(f"| {lab[k]} | {st['n_inst']} | {st['n_samples']} | {st['feasible']:.3f} | "
                         f"{st['agg_gap']:.4f} | {st['mean_obj']:.4g} | {st['s_per_sample']:.1f} | "
                         f"{st['n_below_ref']}/{st['n_inst']} |")
        if pairs:
            lines += ["", f"| A | B | d per-inst {gname} (B - A) +- SE | W/T/L | n | aggregate A -> B | "
                          "d aggregate +- boot SE | identical |",
                      "|---|---|---|---|---|---|---|---|"]
        for ka, kb in pairs:
            p = paired(fg[ka], fg[kb], n_boot, rng, gap)
            p.update({"a": lab[ka], "b": lab[kb]})
            js[fam]["pairs"].append(p)
            if p["n"]:
                z = p["mean"] / p["se"] if p["se"] and p["se"] > 0 else float("nan")
                dz = f"{p['mean']:+.4f} +- {p['se']:.4f} ({z:+.1f} SE)"
                wtl = f"{p['w']}/{p['t']}/{p['l']}"
            else:
                dz, wtl = "-", "-"
            bse = p.get("agg_diff_boot_se", float("nan"))
            lines.append(f"| {lab[ka]} | {lab[kb]} | {dz} | {wtl} | {p['n']}/{p['n_common']} | "
                         f"{p['agg_a']:.4f} -> {p['agg_b']:.4f} | {p['agg_diff']:+.4f} +- {bse:.4f} | "
                         f"{p['identical']}/{p['n_common']} |")
        lines.append("")
    if not lines:
        return "no group matches", js
    lines.append(("abs gap: |mean obj - mean ref|" if gap == "abs" else
                  "signed gap: (mean obj - mean ref), negative when the samples beat the reference,")
                 + f" / max(|mean obj|, |mean ref|) against the {reference}. `below ref`: instances whose "
                 f"mean feasible objective is below the {reference}. Per-instance differences are B - A over instances where both groups have "
                 "a feasible sample (n of the common instances). W/T/L counted for B, negative = B "
                 f"better. Bootstrap: {n_boot} paired instance resamples, seed {seed}.")
    return "\n".join(lines), js


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("rows", nargs="+", metavar="GLOB", help="JSONL row files (globs, quoted)")
    ap.add_argument("--a", default=None, metavar="CKPT:VARIANT", help="group A (the reference group)")
    ap.add_argument("--b", default=None, metavar="CKPT:VARIANT", help="group B (compared against A)")
    ap.add_argument("--base", default=None, metavar="VARIANT",
                    help="without --a/--b: compare every other variant of each checkpoint against this one")
    ap.add_argument("--family", action="append", default=None, help="restrict to these families")
    ap.add_argument("--boot", type=int, default=2000, help="bootstrap resamples (0 = none)")
    ap.add_argument("--seed", type=int, default=12345, help="bootstrap seed")
    ap.add_argument("--json", default=None, metavar="OUT", help="also write the numbers as JSON")
    ap.add_argument("--gap", choices=sorted(GAPS), default="abs",
                    help="abs: |obj - ref| / max(|obj|, |ref|). signed: (obj - ref) / max(|obj|, |ref|), so "
                         "beating a weak reference is not a penalty")
    ap.add_argument("--refs", action="append", default=None, metavar="GLOB",
                    help="replace the stored references by scripts/reference_scip.py sidecar values (ref_new), "
                         "e.g. 'results/refs/t3600_shard*.jsonl'")
    args = ap.parse_args(argv)
    if bool(args.a) != bool(args.b):
        ap.error("--a and --b go together")
    refs = load_refs(args.refs)
    if args.refs and not refs:
        ap.error(f"no reference rows match {args.refs}")
    groups, info = load_groups(args.rows, refs)
    if info["refs_missing"]:
        print(f"WARNING: {info['refs_missing']} instances have no --refs value and keep their stored reference")
    if not info["files"]:
        ap.error(f"no file matches {args.rows}")
    try:
        text, js = report(groups, args.a, args.b, args.base, args.boot, args.seed, args.family, args.gap,
                          f"--refs reference ({', '.join(args.refs)})" if refs else "stored reference")
    except ValueError as exc:                           # an ambiguous or malformed group name
        ap.error(str(exc))
    print(f"{info['files']} files, {info['rows']} rows ({info['duplicates']} duplicates dropped, "
          f"{info['without_samples']} without a samples block)\n")
    print(text)
    if args.json:
        Path(args.json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json).write_text(json.dumps({"info": info, "families": js}, indent=1, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
