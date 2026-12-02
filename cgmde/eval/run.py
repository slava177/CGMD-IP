"""Evaluation runners: K solver-free reverse chains per instance, and CGMD-IP + TR on a dataset split.

* `decode_samples`: K independent reverse chains from full mask (the CGMD-IP sampler). No solver
  is called inside a chain.
* `evaluate_dataset` / `evaluate_instance`: the timed trust-region search around a chain sample
  (arm ``chain_trust_region``, `cgmde.search.trust_region`), one JSONL row per (instance, arm,
  budget, decode seed) with realised parameters, component timers and the incumbent trace.

Static features and the root LP are computed ONCE per instance and shared by every arm of that
instance (charged under ``init``). Every returned solution is re-verified on the ORIGINAL instance.
torch is imported lazily.
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable

import numpy as np

from ..data.dataset import Dataset
from ..instance import Instance
from ..search.result import ArmResult
from ..search.trust_region import TR_BASES, TrustRegionParams

#: Every base arm that reads the network (and the shared static features / root LP): the shared
#: per-instance init runs when one of them is requested.
LEARNED_BASES = TR_BASES


# ---------------------------------------------------------------------------
def sampling_config(cfg):
    """The configuration a K-sample chain records: `cfg` with the residual threshold set to 0.

    The checkpoints store ``m_stop_frac = 0.2`` and ``m_stop_min = 8``, which the chain does not read.
    The rows' ``config_hash`` is the hash of the configuration with both at 0. Every other setting
    (reveal policy, witness guard, LP schedule) is kept.
    """
    return cfg.replace(controller=cfg.controller.replace(m_stop_frac=0.0, m_stop_min=0))


def decode_samples(inst: Instance, k: int, *, model, cfg, device: str = "cpu",
                   static=None, lp_root=None, seed: int = 0,
                   per_sample_budget_s: float = 30.0, return_vectors: bool = False,
                   independent_chains: bool = False, return_drafts: bool = False) -> dict:
    """`k` INDEPENDENT reverse chains from full mask.

    The unit is ONE complete reverse chain producing a full assignment: one `decode_attempt` with
    empty ``sigma0`` and no cutoff. Chain ``i`` draws from ``default_rng([seed, i])``.

    `per_sample_budget_s` is a generous guard against a pathological chain. The block reports
    ``seconds_per_sample`` beside the feasible ratio.

    One `Proposer` is shared across the k samples. Its prediction cache is keyed by state, so samples
    still diverge (each chain draws from the predicted categorical distributions with its own RNG),
    while the network is not re-evaluated on states two samples happen to share.

    The objective gap against a reference is computed later (``scripts/paired_chains.py``), so
    measurement and analysis stay separate.

    ``return_vectors=True`` adds the key ``"vectors"``: a ``(k, inst.n)`` float64 array whose row
    ``i`` is chain ``i``'s verified solution, or NaN where the chain has none (the rows line up
    with ``objectives``). It is not JSON-serialisable, so a caller writing the block as a row
    must pop it first (``scripts/sample_chains.py --save-vectors`` writes it to an ``.npz`` sidecar,
    `cgmde.eval.vectors`). Off by default.

    ``independent_chains=True`` drops the proposer's prediction cache before EVERY chain, so each
    chain pays for its own forward passes: the per-chain cost (``timers['n_model'] / k``,
    ``seconds_per_sample``) is then that of a chain run alone. With the shared 64-entry FIFO cache
    (the default) later chains reuse the states they share with earlier ones. The chains themselves
    are unchanged (a cached prediction is the same forward pass), so the objectives are identical
    (exactly on CPU, and on a GPU as far as its forward pass is deterministic). Adds
    ``"independent_chains": True`` to the block.

    ``cfg.controller.proposal.source != "model"`` runs the network-free control (`Proposer`): the
    same chains with a prior in the network's place. The root LP is computed here when an LP source
    needs it and none was given, and the block gains ``"prior_calls"`` (priors built for fresh
    states, plus ``"prior_lp_fallbacks"`` for ``lp_residual``).

    ``cfg.controller.dual_fixing`` switches on the propagator's objective-based dual fixing
    (`cgmde.propagate`): the block gains ``"dual_fixed"``, per chain the variables of the final state
    fixed by dual fixing (implications, and fixings that were rolled back or remasked away are not
    counted).

    ``return_drafts=True`` adds the key ``"drafts"``, a ``(k, inst.n)`` float64 array of UNVERIFIED
    assignments for solver post-processing (``scripts/complete_sol.py --drafts``). Row ``i`` equals
    row ``i`` of ``"vectors"`` when chain ``i`` has a verified solution. Otherwise it is the chain's
    last full proposed assignment: the token values of its final state (decisions and propagated
    implications) with the pairs its LAST proposed block drew filled in where the final state left
    the token masked (`Proposer.record_draft`: a block that propagation or the LP refuted is rolled
    back, so without this record its values would be lost). Every variable of a token that is neither
    fixed at the end nor in that last block, and every continuous variable, is NaN. Recording draws
    no random numbers and does not change the chains. Like ``"vectors"`` it must be popped before
    the block is written as JSON. Off by default.
    """
    from ..controller.decode import SOURCE_COVER, SOURCE_MODEL, decode_attempt
    from ..controller.propose import Proposer
    from ..features import build_static, root_lp
    from ..propagate import Propagator
    from ..solver.lp import ResidualLP
    from ..utils.budget import Budget, EventLog, Timers

    cfg = sampling_config(cfg)
    feat_cfg = cfg.model.feature_config()
    t0 = time.perf_counter()
    if static is None:
        if lp_root is None and feat_cfg.lp_features:
            lp_root = root_lp(inst)
        static = build_static(inst, feat_cfg, *(lp_root if lp_root is not None else (None, None, None)))
    source = str(getattr(cfg.controller.proposal, "source", "model"))
    if lp_root is None and source in ("lp", "lp_residual"):
        lp_root = root_lp(inst)                  # the LP prior needs it even without LP features
    timers = Timers()
    proposer = Proposer(model, static, cfg.controller.proposal, feat_cfg, device, timers,
                        K=int(cfg.diffusion.K), lp_root=lp_root,
                        prior_lp_time_limit=float(cfg.controller.lp_time_limit))
    if return_drafts:
        proposer.record_draft = True
    propagator = Propagator(inst, dual_fixing=bool(getattr(cfg.controller, "dual_fixing", False)))
    need_lp = cfg.controller.lp_schedule != "never" or inst.cont_idx.size > 0
    lp = ResidualLP(inst) if need_lp else None

    objectives: list[float | None] = []
    n_decoded = 0
    n_feasible_by_chain = 0
    n_guard_hit = 0
    guard_hit_chains: list[bool] = []
    n_cover = 0
    implied_ones: list[int] = []
    implied_cost: list[float] = []
    model_ones: list[int] = []
    model_cost: list[float] = []
    cover_ones: list[int] = []
    cover_cost: list[float] = []
    lp_prunes: list[int] = []
    rollbacks: list[int] = []
    dual_fixed: list[int] = []
    sources: dict[str, int] = {}
    vectors = np.full((int(k), inst.n), np.nan) if return_vectors else None
    drafts = np.full((int(k), inst.n), np.nan) if return_drafts else None
    for i in range(int(k)):
        if independent_chains:
            proposer.reset_cache()                 # this chain pays for its own forward passes
        if drafts is not None:
            proposer.last_draft = []               # nothing of the previous chain may leak in
        budget = Budget(per_sample_budget_s)
        res = decode_attempt(inst, static, proposer, propagator, lp, cfg.controller,
                             {}, None, budget, per_sample_budget_s,
                             np.random.default_rng([int(seed), i]), timers, EventLog(budget),
                             K=int(cfg.diffusion.K))
        # A chain is COMPLETE when it reached a fully fixed assignment, whatever label the accepted
        # solution carries. `raw_decoded_feasible` alone misses the common case: the LP check on the
        # block that fixes the last token finds that (integral) state and accepts it as `lp_witness`
        # before `decode_full` runs. `n_masked_end == 0` on a PASS catches it. An LP witness accepted
        # on a PARTIAL state (possible when lp_witness_min_fixed_frac < 1) leaves tokens masked and is
        # correctly not counted.
        full_pass = res.ok and res.stats.get("n_masked_end") == 0
        # A chain the time guard cut short is no longer a deterministic function of its seed (on CPU,
        # since on a GPU no chain is guaranteed bit-reproducible: the forward pass sums with CUDA index_add).
        # Count such chains so a binding guard is visible.
        hit = float(res.stats.get("wall") or 0.0) >= 0.98 * float(per_sample_budget_s)
        guard_hit_chains.append(bool(hit))
        n_guard_hit += int(hit)
        if res.stats.get("raw_decoded_feasible") is not None or full_pass:
            n_decoded += 1
        n_cover += int(res.stats.get("cover_decisions", 0) or 0)
        lp_prunes.append(int(res.stats.get("lp_prunes", 0) or 0))
        if propagator.dual_fixing:
            # variables of the FINAL state fixed by dual fixing (fixings later rolled back or remasked away
            # are not counted. The propagator's n_dual_fixed counts events)
            fs = res.state
            dual_fixed.append(0 if fs is None else sum(
                1 for rl, ru in zip(fs.reason_lb, fs.reason_ub)
                if (rl and "dual_fix" in rl) or (ru and "dual_fix" in ru)))
        rollbacks.append(int(res.stats.get("rollbacks", 0) or 0))
        # Provenance of the value-1 VAR tokens of the FINAL state, and their objective cost:
        # IMPLIED by propagation (not decided), decided by a MODEL draw, or decided by a COVER decision.
        # `token_source` records who placed each token in the last block that proposed it, and is
        # read only where `decision` is set, so a token decided by cover, freed by a remask and then
        # decided by the model counts as model, and one freed and then implied counts as implied.
        stt = res.state
        if stt is not None:
            tk = stt.tokens if hasattr(stt, "tokens") else inst.tokens()
            fx = np.asarray(stt.fixed)
            dec = np.asarray(stt.decision)
            tsrc = getattr(res, "token_source", None)
            tsrc = np.zeros(fx.size, dtype=np.int8) if tsrc is None else np.asarray(tsrc)

            def _ones(sel: np.ndarray) -> tuple[int, float]:
                vt = np.nonzero((fx >= 0) & sel & (np.asarray(tk.kind) == 0))[0]
                if not vt.size:
                    return 0, 0.0
                val = tk.cand_values[np.asarray(tk.offsets)[vt] + fx[vt]].astype(np.float64)
                ones = vt[val == 1.0]
                return int(ones.size), float(np.sum(inst.c[np.asarray(tk.var)[ones]]))
            for sel, n_l, c_l in ((~dec, implied_ones, implied_cost),
                                  (dec & (tsrc == SOURCE_MODEL), model_ones, model_cost),
                                  (dec & (tsrc == SOURCE_COVER), cover_ones, cover_cost)):
                n1, c1 = _ones(sel)
                n_l.append(n1)
                c_l.append(c1)
        src = res.stats.get("solution_source")
        if src is not None:
            sources[str(src)] = sources.get(str(src), 0) + 1
        obj = None
        if res.x is not None:                      # never trust the attempt's own claim
            ok, info = inst.verify(np.asarray(res.x, dtype=np.float64))
            if ok:
                obj = float(info["objective"])
                n_feasible_by_chain += int(full_pass)
                if vectors is not None:
                    vectors[i] = np.asarray(res.x, dtype=np.float64)
                if drafts is not None:
                    drafts[i] = np.asarray(res.x, dtype=np.float64)
        if drafts is not None and obj is None and res.state is not None:
            # final state's token values, the last block's drawn pairs where it left tokens masked
            tok_idx = np.asarray(res.state.fixed, dtype=np.int64).copy()
            for t, a in proposer.last_draft:
                if tok_idx[int(t)] < 0:
                    tok_idx[int(t)] = int(a)
            drafts[i] = static.tokens.decode(tok_idx, np.full(inst.n, np.nan))
        objectives.append(obj)

    feas = [o for o in objectives if o is not None]
    secs = time.perf_counter() - t0
    out = {
        "k": int(k),
        "n_feasible": len(feas),
        "feasible_ratio": (len(feas) / int(k)) if k else 0.0,
        "n_complete_decodes": n_decoded,
        # Feasible samples whose accepted state was fully fixed by the chain (and propagation),
        # i.e. NOT an LP completion of a partial state. Equals n_feasible when the witness is
        # forbidden (lp_witness_min_fixed_frac = 1.0).
        "n_feasible_by_chain": n_feasible_by_chain,
        "solution_sources": sources,
        "n_guard_hit": n_guard_hit,
        # cover-aware decisions over the k chains (ProposalConfig.cover_decisions)
        "cover_decisions": n_cover,
        "implied_ones": implied_ones,
        "implied_cost": implied_cost,
        # the same split for the DECIDED value-1 tokens: model draws and cover decisions (per chain,
        # model + cover + implied = every value-1 VAR token of the final state)
        "model_ones": model_ones,
        "model_cost": model_cost,
        "cover_ones": cover_ones,
        "cover_cost": cover_cost,
        # per chain, from the attempt's statistics
        "lp_prunes": lp_prunes,
        "rollbacks": rollbacks,
        "objectives": objectives,
        "best_objective": min(feas) if feas else None,
        "mean_feasible_objective": (sum(feas) / len(feas)) if feas else None,
        "seconds": secs,
        "seconds_per_sample": (secs / int(k)) if k else None,
        "timers": timers.asdict(),
        # the configuration sampled with (`sampling_config`)
        "config_hash": cfg.config_hash(),
    }
    # keys that exist only when their (default-off) option is on
    if source != "model":
        out["prior_calls"] = int(proposer.prior_calls)
        if source == "lp_residual":
            out["prior_lp_fallbacks"] = int(proposer.prior_lp_fallbacks)
    if independent_chains:
        out["independent_chains"] = True
    if propagator.dual_fixing:
        # per chain: variables dual-fixed by the propagator (implications, `ControllerConfig.dual_fixing`)
        out["dual_fixed"] = dual_fixed
    if n_guard_hit:
        # per chain: cut short by the time guard (only when one was). Score such a sample as a failure
        out["guard_hit_chains"] = guard_hit_chains
    if vectors is not None:
        out["vectors"] = vectors
    if drafts is not None:
        out["drafts"] = drafts
    return out


def build_arm(name: str) -> Callable[..., ArmResult]:
    """Resolve an arm name to a callable `(inst, budget_s, seed, **ctx) -> ArmResult`."""
    if name == "chain_trust_region":
        return lambda inst, b, s, **ctx: _chain_trust_region(name, inst, b, s, **ctx)
    raise KeyError(f"unknown arm {name!r}")


# ---------------------------------------------------------------------------
# CGMD-IP + TR (arm chain_trust_region): a chain sample, then SCIP in a trust region around it
# ---------------------------------------------------------------------------
#: A chain of the chain phase is not started with less than this much of its window left.
MIN_ATTEMPT_S = 0.05


def _full_mask_forward(inst: Instance, *, model, cfg, device, static) -> tuple[np.ndarray, np.ndarray]:
    """ONE forward pass at the fully masked, UNPROPAGATED state: (per-candidate log-probs, cand_tok).

    The state is a bare `PartialState(inst)`, with no root propagation and no dual fixing (unlike the
    chain's level-0 state), and no temperature is applied.
    """
    import torch

    from ..features import build_graph_dict
    from ..model.batch import GraphBatch
    from ..state import PartialState
    state = PartialState(inst)
    g = build_graph_dict(static, state, cfg=cfg.model.feature_config())
    batch = GraphBatch.collate([g], device)
    with torch.no_grad():
        lp = model.log_probs(batch).detach().cpu().numpy().astype(np.float64)
    return lp, batch.cand_tok.detach().cpu().numpy()


def marginals_from_log_probs(inst: Instance, static, lp: np.ndarray, cand_tok: np.ndarray) -> np.ndarray:
    """p1 (n,): p(x_i = 1) from per-candidate log-probs, NaN on every non-binary variable.

    Each token's candidates are renormalised (softmax of the log-probs). A binary VAR token gives the
    probability of its value-1 candidate (0 when its domain lacks 1, a variable fixed at 0). A GROUP
    member gets its candidate's probability within the group. Only the RANK of p1 is used by the
    trust region, so temperature is irrelevant for binaries.
    """
    from ..instance import VAR_TOKEN
    from ..search.trust_region import binary_mask
    cand_tok = np.asarray(cand_tok, dtype=np.int64)
    if not np.array_equal(cand_tok, np.asarray(static.cand_tok)):
        raise RuntimeError("the batch's candidate layout differs from the static features'")
    tk = static.tokens
    T = int(tk.n_tokens)
    mx = np.full(T, -np.inf)
    np.maximum.at(mx, cand_tok, lp)
    e = np.exp(lp - mx[cand_tok])
    p = e / np.bincount(cand_tok, weights=e, minlength=T)[cand_tok]
    kind = np.asarray(tk.kind)[cand_tok]
    var = np.asarray(static.cand_var, dtype=np.int64)
    p1 = np.full(inst.n, np.nan)
    is_var = kind == VAR_TOKEN
    vt = np.flatnonzero(np.asarray(tk.kind) == VAR_TOKEN)
    p1[np.asarray(tk.var)[vt]] = 0.0                    # a VAR token without a value-1 candidate
    one = is_var & (np.asarray(tk.cand_values) == 1)
    p1[var[one]] = p[one]
    p1[var[~is_var]] = p[~is_var]                       # GROUP member: its share of the group
    p1[~binary_mask(inst)] = np.nan
    return p1


def full_mask_marginals(inst: Instance, *, model, cfg, device, static) -> tuple[np.ndarray, float]:
    """p1 (n,) = p(x_i = 1) at the fully masked, unpropagated state (T = 1), and the forward time.

    One forward pass (`_full_mask_forward`). NaN on non-binary variables.
    """
    t0 = time.perf_counter()
    lp, cand_tok = _full_mask_forward(inst, model=model, cfg=cfg, device=device, static=static)
    t_model = time.perf_counter() - t0
    return marginals_from_log_probs(inst, static, lp, cand_tok), t_model


def tr_config_hash(base: str, cfg, params: TrustRegionParams) -> str:
    """``config_hash`` of a trust-region row: ``tr-v1-<12 hex>`` over (base, sampler, parameters).

    `TrustRegionParams` is not a field of `ExperimentConfig`, so the row hash covers it separately.
    The chain hashes the configuration it actually samples with (`sampling_config`).
    """
    import hashlib
    eff = sampling_config(cfg)
    s = json.dumps({"base": base, "cfg": eff.config_hash(), "tr": params.hash_dict()},
                   sort_keys=True, default=str)
    return "tr-v1-" + hashlib.sha256(s.encode()).hexdigest()[:12]


@dataclass
class ChainPhase:
    """The chain phase of the trust-region search: the best complete sample and how it was obtained.

    ``trace`` is on the phase's own clock (`Budget` started at the phase start). ``seconds`` is the
    phase's wall time. ``stop`` is ``k_reached`` (the requested number of complete samples was
    found), ``share`` (no new chain after the share once a sample existed) or ``cap`` (the hard cap
    was reached without a sample).
    """

    best_x: np.ndarray | None
    best_obj: float | None
    trace: list
    objectives: list
    n_started: int
    n_complete: int
    seconds: float
    stop: str
    timers: dict
    model_calls: int
    config_hash: str
    t_first: float | None = None


def chain_best_sample(inst: Instance, *, model, cfg, device, static, lp_root, seed: int, k_max: int,
                      share_s: float, cap_s: float) -> ChainPhase:
    """Independent from-scratch reverse chains until `k_max` COMPLETE samples exist. The best one.

    `k_max` counts verified samples: a chain that ends without a verified
    solution does not count, and further chains start while the window allows (the search falls
    back to plain SCIP only when no sample exists BY THE CAP). The chains are exactly
    `decode_samples`' (`sampling_config`, one shared `Proposer`, and chain ``i``
    draws from ``default_rng([seed, i])``), so with ample time and every chain feasible the
    objectives equal ``decode_samples(inst, k_max, seed=seed)['objectives']``. The setup
    (proposer, propagator, residual LP) is inside the phase's clock. No new chain starts once
    ``share_s`` has passed and a sample exists, or ``cap_s`` has passed without one. A running chain
    is cut at ``cap_s`` (its deadline on the phase `Budget`).
    """
    from ..controller.decode import decode_attempt
    from ..controller.propose import Proposer
    from ..features import root_lp
    from ..propagate import Propagator
    from ..solver.lp import ResidualLP
    from ..utils.budget import Budget, EventLog, Timers

    budget = Budget(float(cap_s))
    cfg = sampling_config(cfg)
    feat_cfg = cfg.model.feature_config()
    source = str(getattr(cfg.controller.proposal, "source", "model"))
    if lp_root is None and source in ("lp", "lp_residual"):
        lp_root = root_lp(inst)
    timers = Timers()
    proposer = Proposer(model, static, cfg.controller.proposal, feat_cfg, device, timers,
                        K=int(cfg.diffusion.K), lp_root=lp_root,
                        prior_lp_time_limit=float(cfg.controller.lp_time_limit))
    propagator = Propagator(inst, dual_fixing=bool(getattr(cfg.controller, "dual_fixing", False)))
    need_lp = cfg.controller.lp_schedule != "never" or inst.cont_idx.size > 0
    lp = ResidualLP(inst) if need_lp else None
    best_x, best_obj, t_first = None, None, None
    trace: list[tuple[float, float]] = []
    objectives: list[float | None] = []
    n_started = n_complete = model_calls = 0
    stop = None
    try:
        # chains are started until `k_max` COMPLETE samples exist: a chain that ends without a
        # verified solution does not count, and the next one starts while the window allows it
        while n_complete < int(k_max):
            limit = float(cap_s) if best_x is None else float(share_s)
            if budget.spent() >= limit - MIN_ATTEMPT_S:
                stop = "cap" if best_x is None else "share"
                break
            i = n_started
            n_started += 1
            res = decode_attempt(inst, static, proposer, propagator, lp, cfg.controller,
                                 {}, None, budget, float(cap_s),
                                 np.random.default_rng([int(seed), i]), timers, EventLog(budget),
                                 K=int(cfg.diffusion.K))
            model_calls += int(res.stats.get("model_calls", 0) or 0)
            obj = None
            if res.x is not None:                      # never trust the attempt's own claim
                x = np.asarray(res.x, dtype=np.float64)
                ok, info = inst.verify(x)
                if ok:
                    obj = float(info["objective"])
                    n_complete += 1
                    now = budget.spent()                 # one reading: t_first == trace[0][0]
                    if t_first is None:
                        t_first = now
                    if best_obj is None or obj < best_obj - 1e-12:
                        best_x, best_obj = x, obj
                        trace.append((now, obj))
            objectives.append(obj)
    finally:
        if lp is not None:
            lp.close()
    if stop is None:                                   # the loop ended with k_max complete samples
        stop = "k_reached"
    return ChainPhase(best_x=best_x, best_obj=best_obj, trace=trace, objectives=objectives,
                      n_started=n_started, n_complete=n_complete, seconds=budget.spent(), stop=stop,
                      timers=timers.asdict(), model_calls=model_calls, config_hash=cfg.config_hash(),
                      t_first=t_first)


def _chain_fields(params: TrustRegionParams, ch: ChainPhase) -> dict[str, Any]:
    """The ``chain_*`` row fields of the trust-region search."""
    return {"chain_mode": params.chain_mode, "chain_samples_req": int(params.chain_samples),
            "chain_share": float(params.chain_share), "chain_cap": float(params.chain_cap),
            "chain_seconds": float(ch.seconds), "chain_n_started": int(ch.n_started),
            "chain_n_complete": int(ch.n_complete), "chain_objectives": list(ch.objectives),
            "chain_best_obj": ch.best_obj, "chain_t_first": ch.t_first, "chain_stop": ch.stop,
            "chain_model_calls": int(ch.model_calls), "chain_config_hash": ch.config_hash}


def _merge_chain_tail(ch: ChainPhase, ch_trace: list, tail: ArmResult
                      ) -> tuple[np.ndarray | None, float | None, str | None, list[tuple[float, float]]]:
    """The better of the chain's best and the solver step's, and the merged trace: the chain's
    incumbents (already on the search's clock) followed by the solver's STRICT improvements on them.
    Returns ``(x, objective, incumbent phase, trace)``. The phase is ``"chain"`` when SCIP did not
    improve on the chain."""
    best_x, best_obj = tail.x, tail.objective
    phase = tail.info["realised"].get("incumbent_phase")
    if ch.best_obj is not None and (best_obj is None or best_obj >= ch.best_obj - 1e-12):
        best_x, best_obj, phase = ch.best_x, ch.best_obj, "chain"   # SCIP did not improve on it
    trace = list(ch_trace)
    run_best = ch.best_obj
    for t, o in tail.trace:
        if run_best is None or o < run_best - 1e-12:
            trace.append((t, o))
            run_best = o
    return best_x, best_obj, phase, trace


def _chain_trust_region(name: str, inst: Instance, budget_s: float, seed: int, *, model, cfg, device, static,
                        lp_root, params: TrustRegionParams | None = None, **kw: Any) -> ArmResult:
    """CGMD-IP + TR: the reverse chain finds a solution, SCIP improves it inside a trust region.

    Chain phase (charged, ``chain_seconds``, its `Timers` become the row's ``timers``):
    `chain_best_sample` with ``chain_samples`` chains and ``chain_share`` / ``chain_cap`` of the
    budget. The chain runs under the arm's configuration, so the sampler (the FROZEN list of README.md)
    must be passed as ``controller.`` overrides (a checkpoint stores the training-time defaults).

    Solver step (`trust_region_search`, all the remaining time): SCIP restricted to a ball around
    the chain's best sample, the k0 centre zeros with the smallest full-mask p and the k1 centre ones
    with the largest (that forward pass is charged as ``t_model_rank``), warm-started with the centre
    itself (distance 0, so it is accepted). The region is released once it is closed. Without a
    sample by the cap, the rest is plain SCIP (``tr_centre_source = "none"``,
    ``fell_back_to_solver``).

    The result is the better of the chain's best and the solver's. The trace merges the chain's
    incumbents with the solver's strict improvements on them, on the search's clock.
    """
    from ..search.trust_region import (TrustRegion, binary_mask, fell_back_after_infeasible_region,
                                       region_fields, select_centred, trust_region_search,
                                       variable_type_fields)
    params = params or TrustRegionParams()
    params.validate(name)
    t0 = time.perf_counter()
    B = float(budget_s)
    t_call = time.perf_counter() - t0                  # the phase clock starts here
    ch = chain_best_sample(inst, model=model, cfg=cfg, device=device, static=static,
                           lp_root=lp_root, seed=seed, k_max=int(params.chain_samples),
                           share_s=float(params.chain_share) * B, cap_s=float(params.chain_cap) * B)
    centre_source = "chain_samples"
    ch_trace = [(float(t) + t_call, float(o)) for t, o in ch.trace]
    if ch.t_first is not None:
        ch.t_first = float(ch.t_first) + t_call
    elig = binary_mask(inst)
    n_bin = int(elig.sum())
    centre = ch.best_x
    tr = p1 = None
    t_model_rank = t_select = 0.0
    k_raw = (0, 0)
    if centre is None:
        centre_source = "none"
    else:
        ts = time.perf_counter()
        k_raw = params.counts(n_bin, clip=False)
        n_zero = int(np.count_nonzero(elig & (centre < 0.5)))
        n_one = int(np.count_nonzero(elig & (centre > 0.5)))
        if params.rank == "marginal" and (k_raw[0] < n_zero or k_raw[1] < n_one):
            p1, t_model_rank = full_mask_marginals(inst, model=model, cfg=cfg, device=device,
                                                   static=static)
        I0, I1 = select_centred(centre, p1, elig, *k_raw)
        tr = TrustRegion(I0, I1, params.delta_count(I0.size + I1.size), n_bin)
        t_select = time.perf_counter() - ts - t_model_rank
    pre = time.perf_counter() - t0
    tail = trust_region_search(inst, max(0.05, B - pre), seed, tr=tr, warm=centre,
                               emphasis=params.emphasis, release=params.release, t_offset=pre,
                               arm_name=name)
    best_x, best_obj, phase, trace = _merge_chain_tail(ch, ch_trace, tail)
    realised = dict(tail.info["realised"])
    realised.update({
        **variable_type_fields(inst), "incumbent_phase": phase, "tr_centre_source": centre_source,
        # no centre, or (not expected: the centre lies in its own region) a region proved infeasible
        "fell_back_to_solver": bool(centre is None or fell_back_after_infeasible_region(realised)),
        "t_select": float(t_select), **_chain_fields(params, ch)})
    realised.update({"tr_rank": params.rank, "t_model_rank": float(t_model_rank),
                     "tr_marginals": params.marginals,
                     "tr_centre_obj": ch.best_obj if centre is not None else None,
                     "tr_centre_agree": None})
    if tr is not None:
        realised.update(region_fields(params, tr, inst, params.raw_counts(n_bin)))
        if p1 is not None and tr.n_constrained:
            sel = np.concatenate([tr.I0, tr.I1])
            realised["tr_centre_agree"] = float(np.mean((p1[sel] > 0.5) == (centre[sel] > 0.5)))
    wall = time.perf_counter() - t0
    realised["tr_overrun_s"] = float(wall - B)
    return ArmResult(arm=name, x=best_x, objective=best_obj, trace=sorted(trace), wall=wall,
                     status="found" if best_x is not None else "none",
                     solver_seconds=float(tail.solver_seconds), dual_bound=tail.dual_bound,
                     info={"scip_status": tail.info.get("scip_status"), "timers": ch.timers,
                           "realised": realised})


#: `realised` timestamps on the ARM's clock (points in time), shifted with the trace
#: by `_charge_init`.
_ARM_CLOCK_REALISED = ("chain_t_first",)


def _charge_init(res: ArmResult, init_s: float) -> None:
    """Put the shared init on the arm's clock (`evaluate_instance(charge_init=True)`): the arm ran
    with ``B - init_s``, so its trace, first-incumbent time, wall and the arm-clock timestamps of
    `realised` (`_ARM_CLOCK_REALISED`) are shifted by ``init_s``. Durations are not shifted."""
    s = float(init_s)
    res.trace = [(float(t) + s, float(o)) for t, o in (res.trace or [])]
    res.wall = float(res.wall) + s
    if isinstance(res.info, dict) and res.info.get("t_first_incumbent") is not None:
        res.info["t_first_incumbent"] = float(res.info["t_first_incumbent"]) + s
    realised = res.info.get("realised") if isinstance(res.info, dict) else None
    if isinstance(realised, dict):
        for k in _ARM_CLOCK_REALISED:
            if realised.get(k) is not None:
                realised[k] = float(realised[k]) + s


# ---------------------------------------------------------------------------
def row_for(inst: Instance, family: str, arm: ArmResult, budget_s: float, decode_seed: int,
            train_seed: int, config_hash: str | None, reference: dict | None,
            init_seconds: float, base_arm: str | None = None,
            overrides: list[str] | None = None) -> dict:
    """Build the JSONL result row of one (instance, arm, budget, decode seed)."""
    info = arm.info or {}
    timers = info.get("timers", {}) or {}
    realised = dict(info.get("realised", {}) or {})
    if "scip_status" in info:
        realised["scip_status"] = info["scip_status"]
    realised.setdefault("solver_seconds", arm.solver_seconds)
    # The solver's OWN termination status: without it a run that stopped early because SCIP PROVED
    # optimality is indistinguishable from one that was cut short.
    solver_status = info.get("scip_status", info.get("status"))
    if solver_status is not None:
        realised.setdefault("solver_status", str(solver_status))
    t_first = info.get("t_first_incumbent")
    if t_first is None and arm.trace:
        t_first = float(arm.trace[0][0])
    return {
        "family": family, "instance": inst.name, "n": inst.n, "m": inst.m,
        "n_tokens": inst.tokens().n_tokens, "arm": arm.arm, "budget_s": float(budget_s),
        "decode_seed": int(decode_seed), "train_seed": int(train_seed),
        "config_hash": config_hash, "found": bool(arm.found),
        "objective": None if arm.objective is None else float(arm.objective),
        "t_first": None if t_first is None else float(t_first),
        "trace": [[float(t), float(o)] for t, o in (arm.trace or [])],
        "wall": float(arm.wall), "timers": {**timers, "t_init_shared": float(init_seconds)},
        "realised": realised,
        "reference": reference or {},
        "status": arm.status, "error": info.get("reason"),
        "dual_bound": None if not np.isfinite(arm.dual_bound) else float(arm.dual_bound),
        "samples": None,
        # A VARIANT is a base arm run under inference-time overrides (`evaluate.py --variant`).
        # `arm` is then the variant's own name and `overrides` lists its overrides.
        "base_arm": base_arm or arm.arm,
        "overrides": list(overrides) if overrides else None,
    }


def _arm_params(name: str, arm_params: dict | None) -> TrustRegionParams:
    """The `TrustRegionParams` an arm's call takes (the defaults without an `arm_params` entry)."""
    return (arm_params or {}).get(name) or TrustRegionParams()


def fair_regime(row: dict, warm_ran: bool) -> str:
    """The timing switches that changed what THIS row's arm was given, ``+``-joined and sorted ("" when
    none did): ``charge_init`` when its budget was reduced by the shared init
    (``realised.charged_init_s``), ``warm_forward`` for a learned arm of a run whose warm forward pass
    ran. Recorded as ``realised.fair_regime``. Rows of different regimes should not be pooled, since
    `config_hash` does not cover the switches.
    """
    rr = row.get("realised") or {}
    applied = []
    if rr.get("charged_init_s") is not None:
        applied.append("charge_init")
    if warm_ran and row.get("base_arm", row.get("arm")) in LEARNED_BASES:
        applied.append("warm_forward")
    return "+".join(sorted(applied))


def evaluate_instance(inst: Instance, family: str, arms: list[str], budgets: Iterable[float],
                      decode_seeds: Iterable[int], *, model=None, cfg=None, device: str = "cpu",
                      train_seed: int = 0, reference: dict | None = None, log=print,
                      variants: dict | None = None,
                      arm_params: dict[str, TrustRegionParams] | None = None,
                      warm_forward: bool = False, charge_init: bool = False) -> list[dict]:
    """Run every (arm, budget, decode seed) on ONE instance, interleaved, and return rows.

    `variants` maps a variant NAME (usable in `arms`) to ``(base_arm, cfg, overrides)``: the base
    arm run with its own configuration, which may differ from `cfg` only in inference-time
    settings (the controller). Variants run interleaved on the same static features.

    `arm_params` maps an arm NAME (plain or variant) to its `TrustRegionParams`. An arm without an
    entry gets the defaults. Rows carry ``config_hash`` = `tr_config_hash`.

    Timing switches (both off by default, and every row of a run records the ones that were on as
    ``realised.fair_* = true``, ``fair_warm_forward`` only when the warm pass ran, and the ones that
    changed what its arm was given as ``realised.fair_regime``, see `fair_regime`):

    * `warm_forward`: one model forward pass on this instance's fully masked state after the shared
      init, outside every arm's clock and outside ``t_init_shared``, so the first forward pass of the
      process (kernel loading, allocator set-up) does not land in the first arm. `evaluate_dataset`
      sets it for the first instance only. Its time is ``realised.warm_forward_s`` on that
      instance's rows.
    * `charge_init`: the shared per-instance init (root LP and static features, ``t_init_shared``)
      is charged to every arm: the arm gets ``B - t_init_shared`` and its trace, ``t_first`` and
      wall are shifted by it (``realised.charged_init_s``).
    """
    variants = dict(variants or {})
    base_of = {a: (variants[a][0] if a in variants else a) for a in arms}
    static = lp_root = None
    init_s = 0.0
    needs_model = any(b in LEARNED_BASES for b in base_of.values())
    if needs_model:
        if model is None or cfg is None:
            raise ValueError("model and cfg are required for learned arms")
        from ..features import build_static, root_lp
        t0 = time.perf_counter()
        feat_cfg = cfg.model.feature_config()
        for name, (_b, vcfg, _o) in variants.items():
            if vcfg.model.feature_config() != feat_cfg:
                raise ValueError(f"variant {name!r} changes the model's features; variants may only "
                                 f"change inference-time settings")
        lp_root = root_lp(inst) if feat_cfg.lp_features else None
        static = build_static(inst, feat_cfg, *(lp_root or (None, None, None)))
        init_s = time.perf_counter() - t0
    warm_forward_s = None
    if warm_forward and needs_model:
        tw = time.perf_counter()
        _full_mask_forward(inst, model=model, cfg=cfg, device=device, static=static)
        warm_forward_s = time.perf_counter() - tw
    ctx = {"model": model, "cfg": cfg, "device": device, "static": static, "lp_root": lp_root}
    # `fair_warm_forward` only when the pass RAN
    warm_ran = warm_forward_s is not None
    fair = {k: True for k, on in (("fair_warm_forward", warm_ran), ("fair_charge_init", charge_init)) if on}
    rows = []
    for budget in budgets:
        for seed in decode_seeds:
            for name in arms:
                base = base_of[name]
                if name in variants:
                    arm_cfg, overrides = variants[name][1], variants[name][2]
                else:
                    arm_cfg, overrides = cfg, None
                params = _arm_params(name, arm_params)
                charge = bool(charge_init) and base in LEARNED_BASES
                arm_budget = max(0.05, float(budget) - init_s) if charge else float(budget)
                fn = build_arm(base)
                try:
                    res = fn(inst, arm_budget, int(seed), **{**ctx, "cfg": arm_cfg, "params": params})
                except Exception as e:                       # one arm must not kill the run
                    res = ArmResult(arm=base, x=None, objective=None, status="error",
                                    info={"reason": f"{type(e).__name__}: {e}"})
                    log(f"    [ERR] {name}: {type(e).__name__}: {e}")
                res.arm = name
                if charge:
                    _charge_init(res, init_s)
                # the EFFECTIVE configuration of the arm, computed here rather than read back from the
                # result, so an error row carries the same hash
                row_hash = tr_config_hash(base, arm_cfg, params)
                row = row_for(inst, family, res, budget, seed, train_seed, row_hash,
                              reference, init_s, base_arm=base, overrides=overrides)
                if fair:                                 # keys exist only when a switch is on
                    row["realised"].update(fair)
                    if charge:
                        row["realised"]["charged_init_s"] = float(init_s)
                    if warm_forward_s is not None:
                        row["realised"]["warm_forward_s"] = float(warm_forward_s)
                    row["realised"]["fair_regime"] = fair_regime(row, warm_ran)
                rows.append(row)
                log(f"    {inst.name} {name:<16} b={budget:>5.1f}s seed={seed} "
                    f"obj={res.objective} wall={res.wall:.2f}s")
    return rows


def select_instances(n: int, shard: int = 0, n_shards: int = 1, max_instances: int | None = None,
                     first_instance: int = 0) -> list[int]:
    """Dataset indices of one shard: ``first_instance .. n-1``, every `n_shards`-th from the
    shard's offset, capped at `max_instances` per shard."""
    if first_instance < 0:
        raise ValueError("first_instance must be >= 0")
    idx = [i for i in range(int(first_instance), int(n)) if (i - int(first_instance)) % n_shards == shard]
    if max_instances:
        idx = idx[:max_instances]
    return idx


def evaluate_dataset(root: str, family: str, split: str, arms: list[str], budgets, decode_seeds,
                     *, out: str, model=None, cfg=None, device: str = "cpu", train_seed: int = 0,
                     max_instances: int | None = None, shard: int = 0, n_shards: int = 1, log=print,
                     variants: dict | None = None,
                     arm_params: dict[str, TrustRegionParams] | None = None,
                     warm_forward: bool = False, charge_init: bool = False,
                     first_instance: int = 0) -> str:
    """Evaluate a split and write rows to `out` (JSONL, rewritten from scratch). Returns the path.

    `first_instance` skips the split's first instances. The shards and the per-shard
    `max_instances` cap apply to what remains (`select_instances`).

    `arm_params` and the timing switches are passed to `evaluate_instance`. `warm_forward`
    applies to the shard's first instance only (one warm forward pass per process), and every row
    of the run records it (``fair_warm_forward``) when that pass ran.
    """
    data = Dataset(root, family, split)
    idx = select_instances(len(data), shard, n_shards, max_instances, first_instance)
    log(f"[eval] {family}/{split}: {len(idx)} instances, arms={arms}, budgets={list(budgets)}")
    errors_by_arm: dict[str, int] = {}
    attempts_by_arm: dict[str, int] = {}
    outp = Path(out)
    outp.parent.mkdir(parents=True, exist_ok=True)
    first = True
    warm_ran = False
    with outp.open("w") as fh:
        for i in idx:
            inst, pool = data.load(i)
            reference = None
            if pool is not None and pool.X.shape[0]:
                reference = {"ref_obj": float(pool.objs.min()),
                             "ref_dual": float(pool.dual_bound) if np.isfinite(pool.dual_bound) else None,
                             "ref_status": pool.ref_status, "ref_seconds": float(pool.effort_s)}
            rows = evaluate_instance(inst, family, arms, budgets, decode_seeds, model=model,
                                     cfg=cfg, device=device, train_seed=train_seed,
                                     reference=reference, log=log, variants=variants,
                                     arm_params=arm_params,
                                     warm_forward=bool(warm_forward) and first,
                                     charge_init=charge_init)
            if first:
                # the warm pass ran on the process's first instance only, and only with a learned arm
                warm_ran = bool(warm_forward) and any("warm_forward_s" in r["realised"] for r in rows)
            elif warm_ran:                       # ... and it was on for the whole run
                for r in rows:
                    r["realised"]["fair_warm_forward"] = True
                    r["realised"]["fair_regime"] = fair_regime(r, True)
            first = False
            # one write per instance, then flush
            fh.write("".join(json.dumps(r) + "\n" for r in rows))
            fh.flush()
            for r in rows:
                if r.get("status") == "error":
                    errors_by_arm[r["arm"]] = errors_by_arm.get(r["arm"], 0) + 1
                attempts_by_arm[r["arm"]] = attempts_by_arm.get(r["arm"], 0) + 1
    log(f"[eval] wrote {outp}")

    # An arm that failed on EVERY row did not have a bad instance, it has a bug (a wrong signature, a
    # missing checkpoint, an unbuildable solver). The per-arm handler keeps one bad instance from
    # killing a long run, so refuse such an arm loudly, naming the reason.
    dead = sorted(a for a, n in errors_by_arm.items() if n == attempts_by_arm.get(a))
    if dead and attempts_by_arm:
        reasons = {}
        with outp.open() as fh:
            for line in fh:
                r = json.loads(line)
                if r.get("arm") in dead and r.get("error"):
                    reasons.setdefault(r["arm"], r["error"])
        detail = "; ".join(f"{a}: {reasons.get(a, 'unknown')}" for a in dead)
        raise RuntimeError(
            f"arm(s) failed on every single row, which is a bug and not an instance-level "
            f"failure -- {detail}. Rows were still written to {outp} for inspection.")
    if errors_by_arm:
        log(f"[eval] arms with some errors: "
            + ", ".join(f"{a} {n}/{attempts_by_arm[a]}" for a, n in sorted(errors_by_arm.items())))
    return str(outp)
