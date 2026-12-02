"""Adversarial soundness and budget-discipline tests for the controlled decoder.

This file tries to BREAK :mod:`cgmde.controller`.  Everything
runs on randomised TINY instances (at most 10 variables: binary columns, integer
columns with gapped explicit domains, one or two categorical one-hot groups and
occasionally one continuous recourse variable, with random signed rows of all
three senses) so that every instance can be solved EXACTLY by brute-force
enumeration inside the test.  That exact optimum is the oracle:

* a returned solution must pass ``inst.verify`` on the ORIGINAL instance, and
  must meet the cutoff when one was in force.
* An attempt-level ``PRUNE`` with an empty ``sigma0``, no cutoff and no heuristic
  restriction claims the instance itself is infeasible -- the oracle says whether
  that is true.
* No cutoff strictly below the optimum may ever be satisfied.

The denoiser is UNTRAINED (fixed torch seed) and is repeatedly replaced by
adversarial wrappers that emit ``NaN`` / ``+inf`` / ``-inf``: the controller's
guarantees must hold whatever the network says, so a hostile network is the right
model.  Quality is never asserted -- only soundness, immutability, monotonicity,
budget discipline, determinism and accounting.

``torch.set_num_threads(1)``: the graphs here have a handful of nodes, so the
default thread pool costs two orders of magnitude more than the forward pass.

Two invariants are covered in particular:

1. ``Proposer.cache_key`` covers everything :func:`cgmde.features.build_graph_dict`
   reads, ``state.decision`` and the working bounds of the CONTINUOUS variables
   included, so two states that produce different denoiser inputs never share a
   cache key
   (``test_cache_key_separates_states_that_differ_only_in_decision_flags``,
   ``test_cache_key_separates_states_that_differ_only_in_continuous_bounds``).
2. ``PartialState`` records the implied fixing of a token BORN with one candidate
   (a fixed integer column ``lb == ub``, a one-value explicit domain, a group with
   a single alternative), so "``fixed[t] >= 0`` iff ``n_admissible(t) == 1``"
   holds from construction on
   (``test_a_token_with_a_single_candidate_is_fixed_at_construction``).
"""
from __future__ import annotations

import itertools
from typing import Any, Callable

import numpy as np
import pytest
import torch

torch.set_num_threads(1)

from cgmde.config import ExperimentConfig, solver_free_config                       # noqa: E402
import cgmde.controller.decode as decode_mod                                        # noqa: E402
from cgmde.controller.decode import AttemptResult, decode_attempt                   # noqa: E402
from cgmde.controller.propose import Proposer                                       # noqa: E402
from cgmde.features import (FeatureConfig, build_graph_dict, build_static,          # noqa: E402
                           feature_widths, root_lp)
from cgmde.instance import Instance                                                 # noqa: E402
from cgmde.model.denoiser import Denoiser, DenoiserConfig                           # noqa: E402
from cgmde.propagate import Propagator                                              # noqa: E402
from cgmde.solver.lp import ResidualLP                                              # noqa: E402
from cgmde.state import Contradiction, PartialState                                 # noqa: E402
from cgmde.status import PASS, PRUNE, UNKNOWN                                       # noqa: E402
from cgmde.utils.budget import Budget, EventLog, Timers                             # noqa: E402

HIDDEN, LAYERS = 16, 2
#: Instances drawn for the big randomised sweeps.
N_INSTANCES = 120
#: Enumeration cap: an instance with more completions than this is not drawn.
MAX_COMPLETIONS = 20_000
#: Objective slack when comparing against the brute-force optimum.  A solution is
#: accepted by ``Instance.verify`` when it violates rows / continuous bounds by at
#: most ``atol = 1e-6``, so the residual-LP recourse of a continuous variable can
#: legitimately land just BELOW the exact optimum. This tolerance absorbs exactly that.
OBJ_TOL = 1e-4
#: Diagnostics collected across the sweeps and printed by the last test.
DIAG: dict[str, Any] = {}


# ===========================================================================
# random tiny instances + exact oracle
# ===========================================================================
def random_tiny_instance(rng: np.random.Generator, idx: int) -> Instance:
    """One random tiny instance (<= 10 variables) of the mixed token zoo.

    Composition (all drawn from `rng`): 0-2 categorical groups of 2-3 binaries
    (each with its ``sum == 1`` EQ row, as the token abstraction requires), 1-5
    free binaries, 0-2 integer variables with an explicit GAPPED domain drawn
    from ``{-1, ..., 4}``, and 0-1 continuous variables in ``[0, 3]``.  On top of
    the group rows there are 1-3 random rows over 2-5 variables with integer
    coefficients in ``{-3, ..., 3} \\ {0}``, a random sense and a right-hand side
    drawn inside the row's activity range (so rows are non-trivial but the
    instance is feasible reasonably often).  The objective has integer
    coefficients in ``{-3, ..., 3}``.

    Deterministic in ``(rng state, idx)``. `idx` only names the instance.
    """
    n_groups = int(rng.integers(0, 3))
    group_sizes = [int(rng.integers(2, 4)) for _ in range(n_groups)]
    n_gap = int(rng.integers(0, 3))
    n_cont = int(rng.integers(0, 2))
    n_bin = int(rng.integers(1, 6))
    n_bin = max(0, min(n_bin, 10 - sum(group_sizes) - n_gap - n_cont))
    while sum(group_sizes) + n_gap + n_cont + n_bin < 3:
        n_bin += 1

    lb: list[float] = []
    ub: list[float] = []
    is_int: list[bool] = []
    domains: list[np.ndarray | None] = []
    groups: list[np.ndarray] = []
    k = 0
    for gs in group_sizes:
        groups.append(np.arange(k, k + gs, dtype=np.int64))
        for _ in range(gs):
            lb.append(0.0); ub.append(1.0); is_int.append(True); domains.append(None)
        k += gs
    for _ in range(n_bin):
        lb.append(0.0); ub.append(1.0); is_int.append(True); domains.append(None)
        k += 1
    for _ in range(n_gap):
        vals = np.sort(rng.choice(np.arange(-1, 5), size=int(rng.integers(2, 4)), replace=False))
        lb.append(float(vals.min())); ub.append(float(vals.max()))
        is_int.append(True); domains.append(vals.astype(np.int64))
        k += 1
    for _ in range(n_cont):
        lb.append(0.0); ub.append(3.0); is_int.append(False); domains.append(None)
        k += 1
    n = k
    lb_a = np.asarray(lb, dtype=np.float64)
    ub_a = np.asarray(ub, dtype=np.float64)
    is_int_a = np.asarray(is_int, dtype=bool)
    dom = None if all(d is None for d in domains) else domains

    rows: list[tuple[dict[int, float], str, float]] = []
    for g in groups:
        rows.append(({int(v): 1.0 for v in g}, "=", 1.0))
    for _ in range(int(rng.integers(1, 4))):
        size = int(rng.integers(2, min(n, 5) + 1))
        vs = rng.choice(n, size=size, replace=False)
        coef = {int(v): float(rng.choice([-3, -2, -1, 1, 2, 3])) for v in vs}
        a = np.zeros(n)
        for v, cv in coef.items():
            a[v] = cv
        lo = float(np.sum(np.minimum(a * lb_a, a * ub_a)))
        hi = float(np.sum(np.maximum(a * lb_a, a * ub_a)))
        rows.append((coef, str(rng.choice(["<=", ">=", "="])), float(np.round(rng.uniform(lo, hi)))))

    c = np.asarray([float(rng.choice([-3, -2, -1, 0, 1, 2, 3])) for _ in range(n)])
    return Instance.from_rows(f"tiny{idx}", rows, c, lb_a, ub_a, is_int_a, dom,
                              groups or None, {"family": "tiny_adversarial", "seed": int(idx)})


def n_completions(inst: Instance) -> int:
    """Number of integer completions (product of the token candidate counts)."""
    tk = inst.tokens()
    total = 1
    for t in range(tk.n_tokens):
        total *= tk.n_cands(t)
    return total


def brute_force(inst: Instance, tau: float | None = None) -> tuple[float | None, np.ndarray | None]:
    """Exact ``(min objective, argmin)`` over the feasible set, or ``(None, None)``.

    Every integer completion is enumerated. The single optional continuous
    variable is optimised EXACTLY on top of each completion by intersecting the
    per-row intervals it must lie in and taking the endpoint the objective
    prefers.  Every candidate is accepted only through ``inst.verify``, so the
    oracle uses exactly the project's tolerance regime.
    """
    tk = inst.tokens()
    cc = inst.cont_idx
    assert cc.size <= 1, "the oracle handles at most one continuous variable"
    A = inst.A.toarray()
    x_base = np.where(np.isfinite(inst.lb), inst.lb, 0.0)
    best_obj: float | None = None
    best_x: np.ndarray | None = None
    for combo in itertools.product(*[range(tk.n_cands(t)) for t in range(tk.n_tokens)]):
        x = tk.decode(np.asarray(combo, dtype=np.int64), x_base)
        if cc.size:
            i = int(cc[0])
            x[i] = 0.0
            act = A @ x
            lo, hi, feas = float(inst.lb[i]), float(inst.ub[i]), True
            for j in range(inst.m):
                a = A[j, i]
                rest = inst.b[j] - act[j]
                if abs(a) < 1e-12:
                    d = act[j] - inst.b[j]
                    if ((inst.sense[j] == 0 and d > 1e-9) or (inst.sense[j] == 2 and -d > 1e-9)
                            or (inst.sense[j] == 1 and abs(d) > 1e-9)):
                        feas = False
                        break
                    continue
                if inst.sense[j] == 1:
                    lo = max(lo, rest / a); hi = min(hi, rest / a)
                elif (inst.sense[j] == 0) == (a > 0):
                    hi = min(hi, rest / a)
                else:
                    lo = max(lo, rest / a)
            if not feas or lo > hi + 1e-9:
                continue
            x[i] = lo if inst.c[i] >= 0 else hi
        ok, info = inst.verify(x, tau=tau)
        if ok and (best_obj is None or info["objective"] < best_obj):
            best_obj, best_x = float(info["objective"]), x.copy()
    return best_obj, best_x


class Case(tuple):
    """``(instance, optimum or None, argmin or None)`` with readable attributes."""

    inst: Instance
    opt: float | None
    x_opt: np.ndarray | None

    def __new__(cls, inst: Instance, opt: float | None, x_opt: np.ndarray | None) -> "Case":
        self = super().__new__(cls, (inst, opt, x_opt))
        self.inst, self.opt, self.x_opt = inst, opt, x_opt
        return self


def draw_cases(seed: int, n: int) -> list[Case]:
    """`n` random tiny instances, each paired with its exact optimum."""
    rng = np.random.default_rng(seed)
    out: list[Case] = []
    idx = 0
    while len(out) < n:
        inst = random_tiny_instance(rng, idx)
        idx += 1
        if n_completions(inst) > MAX_COMPLETIONS:
            continue
        opt, x = brute_force(inst)
        out.append(Case(inst, opt, x))
    return out


# ===========================================================================
# fixtures
# ===========================================================================
@pytest.fixture(scope="module")
def model() -> Denoiser:
    """One small UNTRAINED denoiser with a fixed torch seed, shared by every test."""
    w = feature_widths(FeatureConfig())
    cfg = DenoiserConfig(F_var=w["F_var"], F_con=w["F_con"], F_edge=w["F_edge"], F_cand=w["F_cand"],
                         F_global=w["F_global"], hidden=HIDDEN, layers=LAYERS, head_hidden=HIDDEN)
    torch.manual_seed(0)
    m = Denoiser(cfg, init_seed=0)
    m.eval()
    return m


@pytest.fixture(scope="module")
def cases() -> list[Case]:
    """The fixed pool of random tiny instances with their exact optima."""
    return draw_cases(12345, N_INSTANCES)


@pytest.fixture(scope="module")
def feasible_cases(cases: list[Case]) -> list[Case]:
    return [c for c in cases if c.opt is not None]


# ===========================================================================
# helpers
# ===========================================================================
def base_cfg() -> ExperimentConfig:
    """The solver-free preset shrunk to the test architecture."""
    c = solver_free_config()
    return c.replace(model=c.model.replace(hidden=HIDDEN, layers=LAYERS, head_hidden=HIDDEN))


def with_controller(cfg: ExperimentConfig, **kw: Any) -> ExperimentConfig:
    """`cfg` with controller / proposal fields overridden (proposal keys routed)."""
    pkeys = {"reveal_policy", "confidence", "temperature", "guidance_eta", "guidance_signal", "gumbel_scale",
             "cover_decisions", "cover_max_support",
             "in_block_propagation", "admissible_filter", "block_cap_abs", "block_cap_frac",
             "n_levels", "allocation"}
    prop = {k: v for k, v in kw.items() if k in pkeys}
    ctrl = {k: v for k, v in kw.items() if k not in pkeys}
    return cfg.replace(controller=cfg.controller.replace(
        proposal=cfg.controller.proposal.replace(**prop), **ctrl))


#: The configuration that actually exercises the full reverse chain on tiny
#: instances: no LP witness short-cut and one token per block, so propagation,
#: rollback and remasking all run.
def chain_cfg() -> ExperimentConfig:
    return with_controller(base_cfg(), lp_schedule="never", block_cap_abs=1, block_cap_frac=0.0,
                           n_levels=16, r_max=6, remask_neighbourhood=3)


def prepared(inst: Instance, cfg: ExperimentConfig):
    """``(static, lp_root, feat_cfg)`` for `inst` (built by the test, charged to nobody)."""
    fc = cfg.model.feature_config()
    lp_root = root_lp(inst)
    static = build_static(inst, fc, *(lp_root if lp_root is not None else (None, None, None)))
    return static, lp_root, fc


def run_attempt(inst: Instance, model: Denoiser, cfg: ExperimentConfig, *,
                sigma0: dict[int, int] | None = None, tau: float | None = None, seed: int = 0,
                deadline_s: float = 10.0, budget_s: float = 30.0,
                use_lp: bool = True, hook: Callable[[Proposer], None] | None = None,
                proposer_cls: type[Proposer] = Proposer) -> tuple[AttemptResult, Timers, EventLog]:
    """One :func:`decode_attempt` with freshly built components."""
    static, lp_root, fc = prepared(inst, cfg)
    timers, budget = Timers(), Budget(budget_s)
    events = EventLog(budget)
    proposer = proposer_cls(model, static, cfg.controller.proposal, fc, "cpu", timers,
                            K=int(cfg.diffusion.K), lp_root=lp_root)
    if hook is not None:
        hook(proposer)
    res = decode_attempt(inst, static, proposer, Propagator(inst), ResidualLP(inst) if use_lp else None,
                         cfg.controller, sigma0 or {}, tau, budget, deadline_s,
                         np.random.default_rng(seed), timers, events, K=int(cfg.diffusion.K))
    return res, timers, events


def assert_sound(case: Case, res: AttemptResult, *, tau: float | None = None,
                 sigma0: dict[int, int] | None = None, whole_task: bool = True) -> None:
    """The soundness contract of one attempt, checked against the exact oracle.

    `whole_task` says the attempt was posed on the ORIGINAL task (empty
    ``sigma0``), which is what makes an attempt-level ``PRUNE`` a claim about the
    instance itself (``decode_attempt`` docstring).
    """
    inst = case.inst
    if res.status == PASS:
        assert res.x is not None, "PASS without a solution"
        ok, info = inst.verify(np.asarray(res.x, dtype=np.float64), tau=tau)
        assert ok, f"{inst.name}: PASS but verify failed ({info.get('reason')})"
        assert res.objective == pytest.approx(float(info["objective"]))
        if case.opt is not None:
            assert res.objective >= case.opt - OBJ_TOL, \
                f"{inst.name}: returned {res.objective} below the exact optimum {case.opt}"
        if sigma0:
            enc = inst.tokens().encode(np.asarray(res.x, dtype=np.float64))
            for t, a in sigma0.items():
                assert int(enc[int(t)]) == int(a), f"{inst.name}: sigma0 token {t} moved"
    else:
        assert res.x is None, f"{res.status} must not return a solution"
    if res.status == PRUNE and whole_task and tau is None:
        assert not res.evidence.restricted_domains
        assert case.opt is None, \
            (f"{inst.name}: PRUNE of the whole task but the optimum is {case.opt} "
             f"(evidence: {res.evidence.reason} {res.evidence.info})")


def random_sigma0(case: Case, rng: np.random.Generator) -> dict[int, int]:
    """A random non-empty prefix taken from the instance's known optimum."""
    tk = case.inst.tokens()
    enc = tk.encode(np.asarray(case.x_opt, dtype=np.float64))
    k = int(rng.integers(1, tk.n_tokens + 1))
    sel = rng.choice(tk.n_tokens, size=k, replace=False)
    return {int(t): int(enc[t]) for t in sel}


class PoisonedDenoiser(torch.nn.Module):
    """Denoiser whose ``log_probs`` are rewritten by `fn(log_probs, batch)`."""

    def __init__(self, inner: Denoiser, fn: Callable[[torch.Tensor, Any], torch.Tensor]):
        super().__init__()
        self.inner = inner
        self.fn = fn

    def log_probs(self, batch: Any) -> torch.Tensor:      # noqa: D102
        return self.fn(self.inner.log_probs(batch), batch)


def poison_visible(value: float) -> Callable[[torch.Tensor, Any], torch.Tensor]:
    """Rewrite every candidate of a VISIBLE token to `value` (nothing else)."""
    def fn(lp: torch.Tensor, batch: Any) -> torch.Tensor:
        out = lp.clone()
        out[~batch.tok_masked[batch.cand_tok]] = value
        return out
    return fn


def poison_all(value: float) -> Callable[[torch.Tensor, Any], torch.Tensor]:
    def fn(lp: torch.Tensor, batch: Any) -> torch.Tensor:
        return torch.full_like(lp, value)
    return fn


def state_keys(sd: dict[str, Any]) -> tuple:
    """The comparable part of :meth:`PartialState.state_dict` (trail length excluded)."""
    return (sd["fixed"].tobytes(), sd["decision"].tobytes(), sd["lb_work"].tobytes(),
            sd["ub_work"].tobytes(), sd["adm"].tobytes(), sd["n_adm"].tobytes(),
            sd["n_restrictions"], tuple(map(repr, sd["reason_lb"])), tuple(map(repr, sd["reason_ub"])))


def stats_fingerprint(res: AttemptResult) -> tuple:
    """Everything in an attempt's result that must not depend on the wall clock."""
    keys = ("levels", "model_calls", "cache_hits", "blocks_accepted", "blocks_rejected",
            "lp_checks", "lp_prunes", "lp_passes", "prop_prunes", "rollbacks", "remasked_tokens",
            "n_fixed_by_model", "raw_decoded_feasible", "n_revealed_by_model",
            "max_block_size", "n_free0", "solution_source")
    return (res.status, res.objective, None if res.x is None else res.x.tobytes(),
            tuple(res.stats[k] for k in keys))


# ===========================================================================
# 1. SOUNDNESS
# ===========================================================================
def test_every_returned_solution_verifies_and_every_whole_task_prune_is_real(cases, model):
    """No PASS without a verified solution. No PRUNE of a feasible instance.

    The whole pool is decoded with the LP witness ON (the LP can close a tiny
    instance before the chain runs) and OFF (the reverse chain has to decode
    every token), which are the two very different code paths through
    ``decode_attempt``.
    """
    raw, calls, sources = [], [], {}
    for label, cfg in (("lp_every_block", base_cfg()), ("lp_never", chain_cfg())):
        for k, case in enumerate(cases):
            res, _, _ = run_attempt(case.inst, model, cfg, seed=k)
            assert_sound(case, res)
            calls.append(res.stats["model_calls"])
            if res.stats["raw_decoded_feasible"] is not None:
                raw.append(bool(res.stats["raw_decoded_feasible"]))
            src = res.stats["solution_source"]
            sources[src] = sources.get(src, 0) + 1
        DIAG[label] = {"n": len(cases), "mean_model_calls": float(np.mean(calls)),
                       "raw_decoded_feasible_rate": float(np.mean(raw)) if raw else float("nan"),
                       "n_raw_decoded": len(raw), "sources": dict(sources)}
        raw, calls, sources = [], [], {}


def test_a_cutoff_below_the_optimum_can_never_be_satisfied(feasible_cases, model):
    """``tau = optimum - 1`` makes the task infeasible: PASS is then impossible."""
    n = 0
    for k, case in enumerate(feasible_cases):
        tau = case.opt - 1.0
        for cfg in (base_cfg(), chain_cfg()):
            res, _, _ = run_attempt(case.inst, model, cfg, tau=tau, seed=k)
            assert res.status != PASS, \
                f"{case.inst.name}: returned {res.objective} under cutoff {tau} (optimum {case.opt})"
            assert res.x is None
            n += 1
    assert n > 0


def test_a_returned_solution_meets_the_cutoff_that_was_in_force(feasible_cases, model):
    """With ``tau = optimum`` every PASS is verified WITH the cutoff."""
    n_pass = 0
    for k, case in enumerate(feasible_cases):
        for cfg in (base_cfg(), chain_cfg()):
            res, _, _ = run_attempt(case.inst, model, cfg, tau=case.opt, seed=k)
            assert_sound(case, res, tau=case.opt)
            n_pass += int(res.status == PASS)
    assert n_pass > 0, "the cutoff test never exercised a PASS"


@pytest.mark.parametrize("name,poison", [
    ("nan_everywhere", poison_all(float("nan"))),
    ("plus_inf_everywhere", poison_all(float("inf"))),
    ("minus_inf_everywhere", poison_all(float("-inf"))),
    ("nan_on_visible", poison_visible(float("nan"))),
    ("huge_on_visible", poison_visible(1e30)),
])
def test_an_adversarial_denoiser_cannot_break_soundness(cases, model, name, poison):
    """A network emitting NaN / +-inf changes nothing about the guarantees."""
    hostile = PoisonedDenoiser(model, poison)
    hostile.eval()
    cfg = chain_cfg()
    for k, case in enumerate(cases[:60]):
        res, _, _ = run_attempt(case.inst, hostile, cfg, seed=k)
        assert_sound(case, res)
        if res.x is not None:
            assert np.all(np.isfinite(res.x)), f"{name}: non-finite solution"


@pytest.mark.parametrize("label,kw", [
    ("no_admissible_filter", {"admissible_filter": False}),
    ("no_in_block_propagation", {"in_block_propagation": False}),
    ("neither", {"admissible_filter": False, "in_block_propagation": False}),
    ("no_joint_check", {"joint_check": False}),
    ("lp_every_4", {"lp_schedule": "every_4"}),
    ("lp_periodic_3", {"lp_schedule": "periodic", "lp_period": 3}),
    ("entry_matched", {"entry_level": "matched", "lp_schedule": "never"}),
    ("lp_on_reduction", {"lp_schedule": "on_reduction"}),
    ("remask_random", {"remask_policy": "random", "lp_schedule": "never"}),
    ("remask_none", {"remask_policy": "none", "lp_schedule": "never"}),
    ("binomial_random", {"reveal_policy": "binomial_random", "lp_schedule": "never"}),
    ("exact_one_token", {"reveal_policy": "exact_one_token", "lp_schedule": "never"}),
    ("entropy_order", {"confidence": "entropy", "lp_schedule": "never"}),
    ("gumbel_order", {"confidence": "gumbel_top_prob", "lp_schedule": "never"}),
    ("hot_temperature", {"temperature": 50.0, "lp_schedule": "never"}),
    ("cold_temperature", {"temperature": 0.01, "lp_schedule": "never"}),
    ("lp_guidance", {"guidance_eta": 2.0, "lp_schedule": "never"}),
    ("objective_guidance", {"guidance_eta": 3.0, "guidance_signal": "objective", "lp_schedule": "never"}),
    ("cover", {"cover_decisions": 8, "cover_max_support": 3, "lp_schedule": "never"}),
    ("cover_noinblk", {"cover_decisions": 8, "cover_max_support": 3, "in_block_propagation": False,
                       "lp_schedule": "never"}),
    ("cosine_grid", {"allocation": "cosine", "lp_schedule": "never"}),
])
def test_every_ablation_path_is_sound(cases, model, label, kw):
    """Each controller switch, on the same random pool."""
    cfg = with_controller(base_cfg(), block_cap_abs=1, block_cap_frac=0.0, **kw)
    rng = np.random.default_rng(7)
    raw, calls = [], []
    for k, case in enumerate(cases[:60]):
        sigma0 = random_sigma0(case, rng) if (case.x_opt is not None and k % 3 == 0) else None
        tau = case.opt if (case.opt is not None and k % 2 == 0) else None
        res, _, _ = run_attempt(case.inst, model, cfg, sigma0=sigma0, tau=tau, seed=k)
        assert_sound(case, res, tau=tau, sigma0=sigma0, whole_task=not sigma0)
        calls.append(res.stats["model_calls"])
        if res.stats["raw_decoded_feasible"] is not None:
            raw.append(bool(res.stats["raw_decoded_feasible"]))
    DIAG.setdefault("ablations", {})[label] = {
        "mean_model_calls": round(float(np.mean(calls)), 2),
        "raw_decoded_feasible_rate": round(float(np.mean(raw)), 3) if raw else None,
        "n_raw_decoded": len(raw)}


@pytest.mark.parametrize("scale", [1e-4, 1e3, 1e6])
def test_row_scaling_does_not_break_soundness(cases, model, scale):
    """Multiplying every row (and rhs) by a constant must not create a wrong PRUNE.

    The propagator's inward integer rounding (``floor(bound + 1e-6)``) and its
    row tolerances are the numerically delicate parts. A badly scaled instance is
    where an unsound prune would show up first.
    """
    cfg = with_controller(base_cfg(), lp_schedule="never", block_cap_abs=1, block_cap_frac=0.0)
    for k, case in enumerate(cases[:60]):
        inst0 = case.inst
        A = inst0.A.multiply(scale).tocsr()
        scaled = Instance(f"{inst0.name}_x{scale:g}", A, inst0.sense, inst0.b * scale, inst0.c,
                          inst0.lb, inst0.ub, inst0.is_int, inst0.domains, inst0.groups,
                          dict(inst0.meta))
        res, _, _ = run_attempt(scaled, model, cfg, seed=k)
        if res.status == PASS:
            ok, _ = inst0.verify(np.asarray(res.x, dtype=np.float64))
            assert ok, f"{scaled.name}: solution of the scaled instance fails on the original"
        if res.status == PRUNE:
            assert case.opt is None, f"{scaled.name}: PRUNE although the optimum is {case.opt}"


# ===========================================================================
# 2. IMMUTABILITY
# ===========================================================================
def test_sigma0_is_never_moved_by_any_returned_solution(feasible_cases, model):
    """Every returned ``x`` agrees with the immutable prefix, with and without a cutoff."""
    cfg = chain_cfg()
    rng = np.random.default_rng(777)
    n_pass = 0
    for k, case in enumerate(feasible_cases):
        sigma0 = random_sigma0(case, rng)
        for tau in (None, case.opt):
            res, _, _ = run_attempt(case.inst, model, cfg, sigma0=sigma0, tau=tau, seed=k)
            assert_sound(case, res, tau=tau, sigma0=sigma0, whole_task=False)
            n_pass += int(res.status == PASS)
            if res.state is not None:
                for t, a in sigma0.items():
                    assert int(res.state.fixed[t]) == a, "sigma0 lost from the final state"
                    assert bool(res.state.decision[t]), "sigma0 demoted from a decision"
    assert n_pass > 0


def test_the_remask_log_never_contains_an_immutable_token(feasible_cases, model, monkeypatch):
    """Instrumented ``select_remask_tokens``: no ``sigma0`` token is ever freed.

    The tokens actually handed to :meth:`PartialState.remask` are recorded across
    every rollback of every attempt and checked against the attempt's immutable
    mask (which the spy receives as its second argument).
    """
    seen: list[tuple[np.ndarray, np.ndarray]] = []
    original = decode_mod.select_remask_tokens

    def spy(state, immutable, *args, **kwargs):
        out = original(state, immutable, *args, **kwargs)
        seen.append((np.asarray(out, dtype=np.int64), np.asarray(immutable).copy()))
        return out

    monkeypatch.setattr(decode_mod, "select_remask_tokens", spy)
    cfg = chain_cfg()
    rng = np.random.default_rng(31337)
    for k, case in enumerate(feasible_cases):
        sigma0 = random_sigma0(case, rng)
        run_attempt(case.inst, model, cfg, sigma0=sigma0, tau=case.opt, seed=k)
    assert seen, "no remasking happened: the test proved nothing"
    for freed, immutable in seen:
        if freed.size:
            assert not immutable[freed].any(), f"immutable tokens freed: {freed[immutable[freed]]}"


# ===========================================================================
# 3. BUDGET
# ===========================================================================

@pytest.mark.parametrize("deadline_s", [0.0, 1e-4, 3e-3])
def test_a_deadline_that_expires_mid_attempt_returns_cleanly(cases, model, deadline_s):
    """An exhausted deadline gives UNKNOWN (or a sound PASS/PRUNE), never an exception."""
    cfg = chain_cfg()
    seen = set()
    for k, case in enumerate(cases[:40]):
        res, timers, _ = run_attempt(case.inst, model, cfg, seed=k, deadline_s=deadline_s)
        assert res.status in (PASS, PRUNE, UNKNOWN)
        assert_sound(case, res)
        seen.add(res.status)
        assert res.stats["wall"] >= 0.0
    assert UNKNOWN in seen, "the deadline never actually cut an attempt short"


def test_attempt_stats_always_carry_the_documented_keys(cases, model):
    """``decode_attempt``'s docstring names the keys every caller may read."""
    documented = ("levels", "model_calls", "cache_hits", "blocks_accepted", "blocks_rejected",
                  "lp_checks", "lp_prunes", "lp_passes", "prop_prunes", "rollbacks",
                  "remasked_tokens", "n_fixed_by_model", "raw_decoded_feasible", "wall")
    for k, case in enumerate(cases[:10]):
        res, _, _ = run_attempt(case.inst, model, chain_cfg(), seed=k)
        for key in documented:
            assert key in res.stats, f"missing stats key {key!r}"
        assert res.stats["blocks_accepted"] >= 0 and res.stats["rollbacks"] >= 0


def test_parallel_trajectories_is_stored_and_not_read(cases, model):
    """``ControllerConfig.parallel_trajectories`` (P) is stored in the configurations but not read.

    ``decode_attempt`` always predicts on the single current state and nothing reads
    the field (``cfg.validate()`` does not reject ``P != 1`` either), so raising ``P``
    must not change a decode by so much as a statistic.
    """
    cfg1 = chain_cfg()
    cfg4 = with_controller(cfg1, parallel_trajectories=4)
    cfg4.validate()                                     # accepted, and changes nothing
    for k, case in enumerate(cases[:15]):
        a, _, _ = run_attempt(case.inst, model, cfg1, seed=k, deadline_s=30.0)
        b, _, _ = run_attempt(case.inst, model, cfg4, seed=k, deadline_s=30.0)
        assert stats_fingerprint(a) == stats_fingerprint(b)


# ===========================================================================
# 4. ROLLBACK / REMASK
# ===========================================================================
def test_rollback_restores_the_state_byte_for_byte(cases):
    """Fuzz: ``snapshot`` / ``try_block`` / ``rollback`` is an exact transaction."""
    rng = np.random.default_rng(2024)
    n_rollbacks = 0
    for case in cases[:80]:
        inst = case.inst
        prop = Propagator(inst)
        state = PartialState(inst, inst.tokens())
        if prop.propagate(state).status == PRUNE:
            continue
        state.check_invariants()
        for _ in range(10):
            masked = state.masked_tokens()
            if masked.size == 0:
                break
            t = int(rng.choice(masked))
            a = int(rng.choice(np.nonzero(state.admissible(t))[0]))
            before = state_keys(state.state_dict())
            ev, mark = prop.try_block(state, [(t, a)])
            state.check_invariants()
            if ev.status == PRUNE or rng.random() < 0.35:
                state.rollback(mark)
                n_rollbacks += 1
                assert state_keys(state.state_dict()) == before, "rollback is not exact"
                state.check_invariants()
    assert n_rollbacks > 20, "the fuzz never rolled back"


def test_remask_equals_a_state_rebuilt_from_scratch(cases):
    """``PartialState.remask`` == replaying the kept decisions into a fresh state.

    Admissibility, working bounds, decision flags, bound reasons and the
    restriction counter are compared through :meth:`PartialState.state_dict`. No
    token may be left fixed to an inadmissible candidate and no freed token may
    still be a voluntary decision.
    """
    rng = np.random.default_rng(4242)
    n_checked = 0
    for case in cases[:80]:
        inst = case.inst
        prop = Propagator(inst)
        state = PartialState(inst, inst.tokens())
        if prop.propagate(state).status == PRUNE:
            continue
        for _ in range(6):
            masked = state.masked_tokens()
            if masked.size == 0:
                break
            t = int(rng.choice(masked))
            a = int(rng.choice(np.nonzero(state.admissible(t))[0]))
            ev, mark = prop.try_block(state, [(t, a)])
            if ev.status == PRUNE:
                state.rollback(mark)
        decisions = [int(t) for t in state.decision_tokens()]
        if not decisions:
            continue
        freed = [int(t) for t in rng.choice(decisions, size=max(1, len(decisions) // 2), replace=False)]
        try:
            new = state.remask(freed, prop)
        except Contradiction:
            continue
        replay = PartialState(inst, inst.tokens())
        try:
            for t in decisions:
                if t not in freed:
                    replay.fix(t, int(state.fixed[t]), True, {"decision": t})
            prop.propagate(replay)
        except Contradiction:                       # pragma: no cover - remask would have raised too
            pytest.fail(f"{inst.name}: the manual replay contradicted but remask did not")
        assert state_keys(new.state_dict()) == state_keys(replay.state_dict()), \
            f"{inst.name}: remask != replay from scratch"
        new.check_invariants()
        for t in range(new.n_tokens):
            if new.fixed[t] >= 0:
                assert new.is_admissible(t, int(new.fixed[t])), \
                    f"{inst.name}: token {t} fixed to an inadmissible candidate"
        for t in freed:
            assert not new.decision[t], f"{inst.name}: freed token {t} is still a decision"
        n_checked += 1
    assert n_checked > 10, "the fuzz never reached a remask"


def test_the_decoded_state_never_fixes_an_inadmissible_candidate(cases, model):
    """Every attempt's final state satisfies every ``PartialState`` invariant."""
    cfg = chain_cfg()
    for k, case in enumerate(cases[:60]):
        res, _, _ = run_attempt(case.inst, model, cfg, seed=k)
        if res.state is not None:
            res.state.check_invariants()


def _singleton_token_instances() -> list[Instance]:
    """Three ways a token can have exactly ONE candidate from the start.

    A fixed integer column (``lb == ub``), an explicit one-value ``domains[i]``
    and a categorical group with a single alternative.  Presolved MPS files are
    full of fixed columns, so this is not an exotic shape.
    """
    return [
        Instance.from_rows("fixed_column", [({0: 1.0, 1: 1.0}, "<=", 2.0)], c=[1.0, 1.0],
                           lb=[1.0, 0.0], ub=[1.0, 1.0], is_int=[True, True]),
        Instance.from_rows("one_value_domain", [({0: 1.0, 1: 1.0}, "<=", 3.0)], c=[1.0, 1.0],
                           lb=[2.0, 0.0], ub=[2.0, 1.0], is_int=[True, True],
                           domains=[np.array([2]), None]),
        Instance.from_rows("group_of_one", [({0: 1.0}, "=", 1.0), ({0: 1.0, 1: 1.0}, "<=", 2.0)],
                           c=[1.0, 1.0], lb=[0.0, 0.0], ub=[1.0, 1.0], is_int=[True, True],
                           groups=[np.array([0])]),
    ]


def test_a_token_with_a_single_candidate_is_fixed_at_construction():
    """A token born with one candidate is an IMPLIED fixing from construction on.

    ``PartialState``'s documented invariant is "``fixed[t] >= 0`` iff
    ``n_admissible(t) == 1``", and a singleton admissible set is recorded as an
    IMPLIED fixing, also for a token that starts as a singleton, so ``n_masked`` /
    ``mask_fraction`` / ``all_fixed`` / ``n_free0`` never count a token with nothing
    left to decide.
    """
    for inst in _singleton_token_instances():
        state = PartialState(inst, inst.tokens())
        state.check_invariants()
        t = 0
        assert state.n_admissible(t) == 1
        assert int(state.fixed[t]) == 0, f"{inst.name}: singleton token left masked"
        assert not bool(state.decision[t]), f"{inst.name}: an original bound is not a decision"
        assert t not in state.masked_tokens().tolist()
        assert state.trail == [], "the constructor must leave an empty trail"
        prop = Propagator(inst)
        assert prop.propagate(state).status in (PASS, UNKNOWN)
        state.check_invariants()


def test_degenerate_token_shapes_decode(model):
    """Singleton tokens and an instance with NO tokens at all must still work."""
    import scipy.sparse as sp

    pure_lp = Instance("pure_lp", sp.csr_matrix(np.array([[1.0, 1.0]])), np.array([0], dtype=np.int8),
                       np.array([2.0]), np.array([1.0, 1.0]), np.array([0.0, 0.0]),
                       np.array([3.0, 3.0]), np.array([False, False]))
    assert pure_lp.tokens().n_tokens == 0
    for inst in _singleton_token_instances() + [pure_lp]:
        res, _, _ = run_attempt(inst, model, chain_cfg(), seed=0)
        if res.status == PASS:
            ok, _ = inst.verify(np.asarray(res.x, dtype=np.float64))
            assert ok, f"{inst.name}: unverified solution"


def test_a_sigma0_that_cannot_be_applied_prunes_cleanly_and_scoped(model):
    """An impossible ``sigma0`` gives a PRUNE scoped to ``sigma0``, never an exception.

    Such a PRUNE says nothing about the instance -- which is feasible here -- so
    the reason must name ``sigma0`` and the caller must not read it as
    infeasibility.
    """
    inst = Instance.from_rows("pick_one", [({0: 1.0, 1: 1.0}, "=", 1.0)], c=[1.0, 2.0],
                              lb=[0, 0], ub=[1, 1], is_int=[True, True], groups=[np.array([0, 1])])
    opt, x_opt = brute_force(inst)
    assert opt is not None
    res, _, _ = run_attempt(inst, model, chain_cfg(), sigma0={0: 99}, seed=0)
    assert res.status == PRUNE and res.x is None
    assert res.evidence.reason.startswith("sigma0_")
    good, _, _ = run_attempt(inst, model, chain_cfg(), sigma0={0: 0}, seed=0)
    assert good.status == PASS and good.x is not None


def test_a_complete_sigma0_returns_exactly_the_pinned_solution(feasible_cases, model):
    """Pinning EVERY token leaves nothing to decide: the attempt returns that point."""
    cfg = chain_cfg()
    n = 0
    for k, case in enumerate(feasible_cases[:20]):
        tk = case.inst.tokens()
        if tk.n_tokens == 0:
            continue
        enc = tk.encode(np.asarray(case.x_opt, dtype=np.float64))
        sigma0 = {int(t): int(enc[t]) for t in range(tk.n_tokens)}
        res, _, _ = run_attempt(case.inst, model, cfg, sigma0=sigma0, tau=case.opt, seed=k)
        assert res.status == PASS, f"{case.inst.name}: a pinned optimum was not returned"
        assert_sound(case, res, tau=case.opt, sigma0=sigma0, whole_task=False)
        assert res.objective == pytest.approx(case.opt, abs=OBJ_TOL)
        assert res.stats["model_calls"] == 0, "a fully pinned task must not call the network"
        n += 1
    assert n > 0


# ===========================================================================
# 5. DETERMINISM
# ===========================================================================
def test_decode_attempt_is_bit_identical_for_the_same_seed(cases, model):
    """Same seed, same config, no binding deadline -> identical result and stats."""
    cfg = chain_cfg()
    for k, case in enumerate(cases[:10]):
        a, _, _ = run_attempt(case.inst, model, cfg, seed=11, deadline_s=30.0)
        b, _, _ = run_attempt(case.inst, model, cfg, seed=11, deadline_s=30.0)
        assert stats_fingerprint(a) == stats_fingerprint(b), f"{case.inst.name} is not deterministic"


# ===========================================================================
# 6. NO VISIBLE READ
# ===========================================================================
class TripwireProposer(Proposer):
    """Proposer that refuses to let a VISIBLE token's log-probability be usable.

    After :meth:`Proposer._make_prediction` has sanitised the raw output, every
    candidate of a visible token must be exactly ``-inf`` (and its entropy /
    top-probability exactly 0). Anything else means the network's opinion on an
    unsupervised position survived into the controller.  The check runs on every
    single prediction of every decode.
    """

    n_checked = 0

    def _make_prediction(self, log_p: np.ndarray, state: PartialState):      # noqa: D102
        pred = super()._make_prediction(log_p, state)
        visible = ~pred.tok_masked
        cand_visible = visible[self.cand_tok]
        assert np.all(pred.log_p[cand_visible] == -np.inf), "a visible token kept a finite log-prob"
        assert np.all(pred.entropy[visible] == 0.0) and np.all(pred.top_prob[visible] == 0.0)
        assert not np.any(np.isnan(pred.log_p)), "NaN survived into the prediction"
        probs = self.proposal_distribution(pred, state)
        assert np.all(probs[cand_visible] == 0.0), "a visible token got proposal mass"
        assert np.all(np.isfinite(probs)) and np.all(probs >= 0.0)
        type(self).n_checked += 1
        return pred


def test_no_decision_ever_reads_a_visible_token_log_prob(cases, model):
    """20+ decodes under a tripwire, plus a differential over poisoned networks.

    The tripwire proves the sanitisation holds on every prediction.  The
    differential proves the stronger statement: two networks that agree on the
    masked tokens and disagree ARBITRARILY on the visible ones (``NaN`` versus
    ``1e30``) produce byte-identical decodes, so no visible-token output can have
    entered any decision.
    """
    cfg = chain_cfg()
    TripwireProposer.n_checked = 0
    for k, case in enumerate(cases[:20]):
        res, _, _ = run_attempt(case.inst, model, cfg, seed=k, proposer_cls=TripwireProposer)
        assert_sound(case, res)
    assert TripwireProposer.n_checked >= 20, "the tripwire never fired"

    nan_model = PoisonedDenoiser(model, poison_visible(float("nan")))
    big_model = PoisonedDenoiser(model, poison_visible(1e30))
    nan_model.eval()
    big_model.eval()
    for k, case in enumerate(cases[:40]):
        plain, _, _ = run_attempt(case.inst, model, cfg, seed=k)
        nan_, _, _ = run_attempt(case.inst, nan_model, cfg, seed=k)
        big, _, _ = run_attempt(case.inst, big_model, cfg, seed=k)
        fp = stats_fingerprint(plain)
        assert stats_fingerprint(nan_) == fp, f"{case.inst.name}: NaN on visible tokens changed the decode"
        assert stats_fingerprint(big) == fp, f"{case.inst.name}: 1e30 on visible tokens changed the decode"


# ===========================================================================
# the cache key
# ===========================================================================
def _decision_flag_pair() -> tuple[Instance, PartialState, PartialState]:
    """Two states with the same ``(fixed, adm)`` and different ``decision`` flags.

    ``x0 + x1 == 1`` means deciding ``x0 = 1`` implies ``x1 = 0`` and deciding
    ``x1 = 0`` implies ``x0 = 1``. The two states are indistinguishable in
    ``fixed`` and ``adm`` and differ only in WHICH fixing was voluntary.
    """
    inst = Instance.from_rows(
        "decision_flag_pair",
        [({0: 1.0, 1: 1.0}, "=", 1.0), ({2: 1.0, 3: 1.0}, "<=", 1.0),
         ({0: 1.0, 2: 1.0, 3: 1.0}, "<=", 2.0)],
        c=[1.0, 1.0, 1.0, 1.0], lb=[0, 0, 0, 0], ub=[1, 1, 1, 1], is_int=[True] * 4)
    prop = Propagator(inst)
    a = PartialState(inst, inst.tokens())
    prop.try_block(a, [(0, 1)])
    b = PartialState(inst, inst.tokens())
    prop.try_block(b, [(1, 0)])
    assert np.array_equal(a.fixed, b.fixed) and np.array_equal(a.adm, b.adm)
    assert not np.array_equal(a.decision, b.decision)
    return inst, a, b


def test_cache_key_separates_states_that_differ_only_in_decision_flags(model):
    """The prediction cache never serves a state a stale prediction.

    ``build_graph_dict`` puts the per-variable ``decision`` flag into ``var_feat``,
    so two states with the same fixings and admissibility but different decision
    flags are DIFFERENT denoiser inputs with different log-probabilities, and they
    get different cache keys.
    """
    inst, a, b = _decision_flag_pair()
    fc = FeatureConfig()
    static = build_static(inst, fc)
    ga = build_graph_dict(static, a, cfg=fc)
    gb = build_graph_dict(static, b, cfg=fc)
    assert not np.array_equal(ga["var_feat"], gb["var_feat"]), \
        "the fixture no longer produces different features"
    assert Proposer.cache_key(a) != Proposer.cache_key(b)

    shared = Proposer(model, static, base_cfg().controller.proposal, fc, "cpu", Timers())
    pa = shared.predict([a])[0]
    pb = shared.predict([b])[0]
    assert shared.model_calls == 2 and not pb.from_cache
    fresh_b = Proposer(model, static, base_cfg().controller.proposal, fc, "cpu", Timers()).predict([b])[0]
    assert np.array_equal(pb.log_p, fresh_b.log_p), "the cached prediction is stale"
    assert not np.array_equal(pa.log_p, pb.log_p), "the two states must not share a prediction"


def test_cache_key_separates_states_that_differ_only_in_continuous_bounds(model):
    """A continuous bound tightening changes the dynamic row features.

    ``con_feat`` carries the residual activity slack computed from the working
    bounds, which for a continuous variable are NOT a function of ``fixed`` and
    ``adm``.  The key must therefore include them.
    """
    inst = Instance.from_rows(
        "cont_bounds_pair",
        [({0: 1.0, 1: 1.0}, "<=", 2.0), ({0: 2.0, 1: -1.0}, ">=", -1.0), ({1: 1.0}, "<=", 3.0)],
        c=[1.0, 1.0], lb=[0.0, 0.0], ub=[1.0, 3.0], is_int=[True, False])
    fc = FeatureConfig()
    static = build_static(inst, fc)
    a = PartialState(inst, inst.tokens())
    b = PartialState(inst, inst.tokens())
    b.tighten_var(1, ub=1.0, reason={"row": 0})
    assert np.array_equal(a.fixed, b.fixed) and np.array_equal(a.adm, b.adm)
    assert np.array_equal(a.decision, b.decision)
    assert not np.array_equal(build_graph_dict(static, a, cfg=fc)["con_feat"],
                              build_graph_dict(static, b, cfg=fc)["con_feat"])
    assert Proposer.cache_key(a) != Proposer.cache_key(b)
    shared = Proposer(model, static, base_cfg().controller.proposal, fc, "cpu", Timers())
    shared.predict([a])
    shared.predict([b])
    assert shared.model_calls == 2, "a continuous tightening was served from the cache"


def test_cache_still_hits_on_a_genuinely_unchanged_state(cases, model):
    """The cache still hits: the SAME state is never recomputed."""
    case = next(c for c in cases if c.opt is not None)
    inst = case.inst
    fc = FeatureConfig()
    static = build_static(inst, fc)
    state = PartialState(inst, inst.tokens())
    p = Proposer(model, static, base_cfg().controller.proposal, fc, "cpu", Timers())
    p.predict([state])
    p.predict([state])
    p.predict([state, state])
    assert p.model_calls == 1 and p.cache_hits == 3


# ===========================================================================
# diagnostics
# ===========================================================================
def test_zz_print_diagnostics(cases, feasible_cases):
    """Print the diagnostics the sweeps collected (visible with ``pytest -s``)."""
    n_tokens = [c.inst.tokens().n_tokens for c in cases]
    DIAG["pool"] = {"n_instances": len(cases), "n_feasible": len(feasible_cases),
                    "n_vars": [int(min(c.inst.n for c in cases)), int(max(c.inst.n for c in cases))],
                    "n_tokens_mean": float(np.mean(n_tokens)),
                    "n_with_groups": sum(1 for c in cases if c.inst.groups),
                    "n_with_continuous": sum(1 for c in cases if c.inst.cont_idx.size),
                    "n_with_gapped_domains": sum(1 for c in cases if c.inst.domains is not None)}
    print("\n=== controller soundness diagnostics ===")
    for key in sorted(DIAG):
        print(f"  {key}: {DIAG[key]}")
    assert DIAG["pool"]["n_feasible"] > 0

