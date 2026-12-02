"""Tests for cgmde.controller: the proposal and one decoding attempt.

Everything runs on the CPU with an UNTRAINED denoiser (fixed torch seed) and
tiny instances.  That is deliberate: the controller's guarantees -- soundness of
every returned solution, immutability of ``sigma0``, transactional rollback,
correct accounting -- must hold whatever the network says, so an untrained model
is a perfectly good adversary.  Quality is never asserted, only soundness and
bookkeeping.

``torch.set_num_threads(1)``: on a many-core machine a forward pass over a tiny
graph is far slower with many threads (pure thread contention), which would make
these tests minutes long for no reason.
"""
from __future__ import annotations

import math

import numpy as np
import pytest
import torch

torch.set_num_threads(1)

from cgmde.config import ExperimentConfig, solver_free_config                        # noqa: E402
from cgmde.controller.decode import AttemptResult, decode_attempt, select_remask_tokens  # noqa: E402
from cgmde.controller.propose import Proposer                                        # noqa: E402
from cgmde.features import FeatureConfig, build_static, feature_widths, root_lp      # noqa: E402
from cgmde.generators import ecole_gen as ecole                                      # noqa: E402
from cgmde.instance import Instance                                                  # noqa: E402
from cgmde.model.denoiser import Denoiser, DenoiserConfig                            # noqa: E402
from cgmde.propagate import Propagator                                               # noqa: E402
from cgmde.solver.lp import ResidualLP                                               # noqa: E402
from cgmde.state import PartialState                                                 # noqa: E402
from cgmde.status import PASS, UNKNOWN                                                # noqa: E402
from cgmde.utils.budget import Budget, EventLog, Timers                              # noqa: E402

HIDDEN, LAYERS = 32, 2


# ---------------------------------------------------------------------------
# fixtures and helpers
# ---------------------------------------------------------------------------
@pytest.fixture(scope="module")
def setcover() -> Instance:
    """The tiny set-cover instance every decoding test uses (12 rows, 24 columns)."""
    return ecole.sample("setcover", 1, n_rows=12, n_cols=24, density=0.25)


@pytest.fixture(scope="module")
def model() -> Denoiser:
    """One untrained denoiser, small and deterministic, shared by every test."""
    w = feature_widths(FeatureConfig())
    cfg = DenoiserConfig(F_var=w["F_var"], F_con=w["F_con"], F_edge=w["F_edge"], F_cand=w["F_cand"],
                         F_global=w["F_global"], hidden=HIDDEN, layers=LAYERS, head_hidden=HIDDEN)
    torch.manual_seed(0)
    m = Denoiser(cfg, init_seed=0)
    m.eval()
    return m


def small_cfg(base: ExperimentConfig) -> ExperimentConfig:
    """`base` with the small test architecture (the widths are data-driven anyway)."""
    return base.replace(model=base.model.replace(hidden=HIDDEN, layers=LAYERS))


def prepared(inst: Instance, cfg: ExperimentConfig):
    """``(static, lp_root, feat_cfg)`` for `inst` under `cfg` (charged to nobody: tests)."""
    fc = cfg.model.feature_config()
    lp_root = root_lp(inst)
    static = build_static(inst, fc, *(lp_root if lp_root is not None else (None, None, None)))
    return static, lp_root, fc


def run_attempt(inst: Instance, model: Denoiser, cfg: ExperimentConfig, *, sigma0=None, tau=None,
                seed: int = 0, budget_s: float = 20.0, deadline_s: float = 10.0,
                lp: ResidualLP | None = "auto", hook=None) -> AttemptResult:
    """One :func:`decode_attempt` with freshly built components (returns the result).

    `hook` is called with the :class:`Proposer` before decoding, which is how the
    tests monkeypatch sampling and ordering.
    """
    static, lp_root, fc = prepared(inst, cfg)
    timers, budget = Timers(), Budget(budget_s)
    events = EventLog(budget)
    proposer = Proposer(model, static, cfg.controller.proposal, fc, "cpu", timers,
                        K=int(cfg.diffusion.K), lp_root=lp_root)
    if hook is not None:
        hook(proposer)
    lp_obj = ResidualLP(inst) if lp == "auto" else lp
    res = decode_attempt(inst, static, proposer, Propagator(inst), lp_obj, cfg.controller,
                         sigma0 or {}, tau, budget, deadline_s, np.random.default_rng(seed), timers,
                         events, K=int(cfg.diffusion.K))
    res.stats["_timers"] = timers.asdict()
    return res


def assert_sound(inst: Instance, res: AttemptResult, tau: float | None = None) -> None:
    """The one invariant every test asserts: PASS iff a verified solution is returned."""
    if res.status == PASS:
        assert res.x is not None, "PASS without a solution"
        ok, info = inst.verify(np.asarray(res.x, dtype=np.float64), tau=tau)
        assert ok, f"PASS but verify failed: {info.get('reason')}"
        assert res.objective == pytest.approx(float(info["objective"]))
    else:
        assert res.x is None, f"{res.status} must not return a solution"


def equality_pairs_instance() -> Instance:
    """Three equality pairs ``z0+z1 == 1``, ``z2+z3 == 1``, ``z4+z5 == 1``.

    The factorised-block caveat in its smallest form: every token's
    marginal can be perfect while an independent joint draw over a pair is
    infeasible with probability 1/2.  Every transversal is feasible, so the
    controller must always finish.
    """
    return Instance.from_rows(
        "eqpairs",
        [({0: 1.0, 1: 1.0}, "==", 1.0), ({2: 1.0, 3: 1.0}, "==", 1.0), ({4: 1.0, 5: 1.0}, "==", 1.0)],
        c=[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], lb=[0.0] * 6, ub=[1.0] * 6, is_int=[True] * 6)


# ---------------------------------------------------------------------------
# 1. solver-free decoding
# ---------------------------------------------------------------------------
def test_solver_free_decode_is_sound_and_solver_free(setcover, model):
    """The solver-free chain on the tiny set cover: no MILP inside the attempt, PASS iff verified."""
    cfg = small_cfg(solver_free_config())
    res = run_attempt(setcover, model, cfg, seed=0)
    assert_sound(setcover, res)
    assert res.stats["_timers"]["t_milp"] == 0.0, "the chain must not call a MILP solver"
    assert "raw_decoded_feasible" in res.stats
    print("solver-free:", res.status, res.objective, "source", res.stats["solution_source"])


def test_solver_free_decodes_every_token_without_the_lp(setcover, model):
    """With the LP switched off the reverse process alone fixes every token.

    (With ``lp_schedule='every_block'`` this tiny instance's LP relaxation is
    already integral, so the attempt legitimately ends on the LP witness at the
    first block -- see ``stats['solution_source']`` -- and never decodes.)
    """
    base = solver_free_config()
    cfg = small_cfg(base.replace(controller=base.controller.replace(lp_schedule="never")))
    res = run_attempt(setcover, model, cfg, seed=0)
    assert_sound(setcover, res)
    assert res.stats["solution_source"] == "decoded"
    assert res.state is not None and res.state.all_fixed()
    assert res.stats["n_masked_end"] == 0
    assert res.stats["n_fixed_by_model"] == setcover.tokens().n_tokens
    assert res.stats["raw_decoded_feasible"] is True
    assert (res.status == PASS) == bool(res.stats["raw_decoded_feasible"])
    assert res.stats["blocks_accepted"] > 0 and res.stats["levels"] > 1
    # the decoded x is the decoded state itself
    x_state, _ = res.state.partial_vector()
    assert np.array_equal(np.round(res.x), np.round(x_state))


# ---------------------------------------------------------------------------
# 2. sigma0 is immutable, also across remasking
# ---------------------------------------------------------------------------
def test_select_remask_never_frees_sigma0(setcover, model):
    """Unit check of the remask selection: immutable tokens are never returned."""
    inst = setcover
    state = PartialState(inst)
    prop = Propagator(inst)
    T = state.n_tokens
    immutable = np.zeros(T, dtype=bool)
    for t in (0, 1, 2):
        state.fix(t, 1, True, {"decision": t, "sigma0": True})
        immutable[t] = True
    for t in (5, 6, 7, 8):
        if state.fixed[t] < 0:
            state.fix(t, 1, True, {"decision": t})
    prop.propagate(state)
    conf = np.full(T, np.nan)
    conf[[5, 6, 7, 8]] = [0.9, 0.1, 0.5, 0.4]
    cfg = solver_free_config().controller
    rng = np.random.default_rng(0)
    for policy in ("conflict", "random", "none"):
        c = cfg.replace(remask_policy=policy)
        freed = select_remask_tokens(state, immutable, conf, [5, 6], None, c, rng)
        assert not immutable[np.asarray(freed, dtype=np.int64)].any() if freed else True
        assert all(state.decision[t] for t in freed)
        if policy == "none":
            assert freed == []
        else:
            assert freed, f"policy {policy} produced no tokens to free"


def test_sigma0_survives_every_rollback(setcover, model):
    """An unreachable cutoff forces the full rollback / remask loop. Sigma0 never moves."""
    base = solver_free_config()
    cfg = small_cfg(base.replace(controller=base.controller.replace(
        lp_schedule="never", remask_policy="conflict", r_max=3)))
    sigma0 = {0: 1, 3: 1, 7: 0}
    res = run_attempt(setcover, model, cfg, sigma0=sigma0, tau=1.0, seed=1)
    assert res.status == UNKNOWN and res.x is None            # nothing can meet tau = 1
    assert res.stats["rollbacks"] == 3, res.stats
    assert res.stats["remasked_tokens"] > 0
    assert res.state is not None
    for t, a in sigma0.items():
        assert res.state.fixed[t] == a, f"sigma0 token {t} moved"
        assert res.state.decision[t]
    # and the same run with remasking off does not roll back at all
    cfg_none = cfg.replace(controller=cfg.controller.replace(remask_policy="none"))
    res2 = run_attempt(setcover, model, cfg_none, sigma0=sigma0, tau=1.0, seed=1)
    assert res2.stats["rollbacks"] == 0 and res2.stats["remasked_tokens"] == 0
    for t, a in sigma0.items():
        assert res2.state.fixed[t] == a


# ---------------------------------------------------------------------------
# 3. joint rejection and halving (the factorised-block caveat)
# ---------------------------------------------------------------------------
def test_joint_rejection_halves_the_block_and_still_completes(model):
    """Worst-case sampling on three equality pairs: blocks are rejected, then halved.

    The proposal is forced to put every token at value 1 and the reveal order to
    be the token order, so the first proposed block contains BOTH members of a
    pair -- exactly the independent-joint-draw failure.  With
    in-block propagation switched off the joint check is the only thing that can
    catch it: the whole block must be rolled back, halved and retried, and the
    attempt must still finish with a verified solution.
    """
    inst = equality_pairs_instance()
    base = solver_free_config()
    cfg = small_cfg(base.replace(controller=base.controller.replace(
        lp_schedule="never", a_max=4, r_max=4,
        proposal=base.controller.proposal.replace(n_levels=2, in_block_propagation=False))))

    def worst_case(proposer: Proposer) -> None:
        proposer.order = lambda pred, state, rng: np.sort(state.masked_tokens()).astype(np.int64)
        proposer._draw = lambda probs, state, t, rng: (proposer.tokens.n_cands(t) - 1, 1.0)

    res = run_attempt(inst, model, cfg, seed=0, hook=worst_case)
    assert_sound(inst, res)
    assert res.status == PASS, res.stats
    assert res.stats["blocks_rejected"] > 0, "the joint check never fired"
    assert res.stats["rollbacks"] <= cfg.controller.r_max
    assert res.state.all_fixed()
    x = np.asarray(res.x)
    assert np.allclose([x[0] + x[1], x[2] + x[3], x[4] + x[5]], 1.0)
    print("worst case:", res.stats["blocks_accepted"], "accepted,",
          res.stats["blocks_rejected"], "rejected, x =", x.tolist())


# ---------------------------------------------------------------------------
# 4. the LP schedule
# ---------------------------------------------------------------------------
def test_lp_schedule_every_block_vs_never(setcover, model):
    """``'every_block'`` charges LP checks, ``'never'`` charges none."""
    base = solver_free_config()
    cfg_every = small_cfg(base.replace(controller=base.controller.replace(lp_schedule="every_block")))
    cfg_never = small_cfg(base.replace(controller=base.controller.replace(lp_schedule="never")))
    r_every = run_attempt(setcover, model, cfg_every, seed=2)
    r_never = run_attempt(setcover, model, cfg_never, seed=2)
    assert r_every.stats["lp_checks"] > 0
    assert r_every.stats["_timers"]["t_lp"] > 0.0
    assert r_never.stats["lp_checks"] == 0
    assert r_never.stats["lp_prunes"] == 0 and r_never.stats["lp_passes"] == 0
    assert r_never.stats["_timers"]["t_lp"] == 0.0
    assert_sound(setcover, r_every)
    assert_sound(setcover, r_never)


def test_lp_schedule_periodic_runs_the_lp_on_every_kth_nonempty_block(setcover, model):
    """``'periodic'`` with ``lp_period = k`` checks the LP on non-empty blocks k, 2k, ... (plus the
    re-checks owed after a prune, none here: no cutoff, and set cover's LP is always feasible)."""
    base = solver_free_config()
    for k in (1, 3):
        cfg = small_cfg(base.replace(controller=base.controller.replace(
            lp_schedule="periodic", lp_period=k, lp_witness_min_fixed_frac=1.0)))
        res = run_attempt(setcover, model, cfg, seed=2)
        assert_sound(setcover, res)
        assert res.stats["lp_prunes"] == 0
        # non-empty blocks = the committed ones + a final block that an accepted LP witness ended before its commit
        # (decode.py: "an accepted LP witness returns from here without reaching the commit below", and with
        # lp_witness_min_fixed_frac = 1.0 that is the last block of the chain, as on this Ecole draw)
        n_nonempty = res.stats["blocks_accepted"] + (res.stats.get("solution_source") == "lp_witness")
        assert res.stats["lp_checks"] == n_nonempty // k, (k, res.stats)


def test_periodic_lp_keeps_checking_after_a_prune(setcover, model):
    """A prune under a periodic schedule must not let the halved retry through unchecked: the LP is
    owed on every following block until one survives. With an unattainable cutoff (tau below any
    set-cover cost) every checked block is pruned, so at most k-1 unchecked blocks can ever be
    committed -- the ones before the first due check."""
    base = solver_free_config()
    k = 4
    cfg = small_cfg(base.replace(controller=base.controller.replace(
        lp_schedule="periodic", lp_period=k, lp_witness_min_fixed_frac=1.0)))
    res = run_attempt(setcover, model, cfg, seed=2, tau=-1.0)
    assert res.status != PASS
    assert res.stats["lp_prunes"] >= 1
    assert res.stats["blocks_accepted"] <= k - 1, res.stats


def test_lp_witness_period_spaces_out_witness_acceptance(setcover, model):
    """``lp_witness_period``: the LP still runs (and may prune) on every block, but an integral
    witness may end the attempt only on every k-th non-empty block. With an enormous period it
    never does, so every LP pass is declined."""
    base = solver_free_config()
    cfg = small_cfg(base.replace(controller=base.controller.replace(lp_witness_period=10 ** 6)))
    res = run_attempt(setcover, model, cfg, seed=4)
    assert_sound(setcover, res)
    assert res.stats.get("solution_source") != "lp_witness"
    assert res.stats.get("lp_witness_declined", 0) == res.stats["lp_passes"]
    assert res.stats["lp_checks"] == res.stats["blocks_accepted"] + res.stats["lp_prunes"]


def test_entry_level_matched_only_changes_attempts_that_start_partly_fixed(setcover, model):
    """``entry_level='matched'`` enters at the level matching the unmasked fraction.

    From full mask (nothing fixed at the root) it must be IDENTICAL to ``'top'``. With a
    sigma0 fixing most tokens it must need no more levels than ``'top'``, which starts
    at the fully-masked level and reveals only ~|M|/n_levels tokens per level.
    """
    base = small_cfg(solver_free_config())
    top = base.replace(controller=base.controller.replace(lp_schedule="never"))
    matched = top.replace(controller=top.controller.replace(entry_level="matched"))
    a, b = run_attempt(setcover, model, top, seed=5), run_attempt(setcover, model, matched, seed=5)
    st = PartialState(setcover, setcover.tokens())
    if Propagator(setcover).propagate(st).status != "PRUNE" and st.n_masked() == st.n_tokens:
        assert a.status == b.status and a.objective == b.objective
        assert a.stats["levels"] == b.stats["levels"]
    ok = a if a.x is not None else b
    if ok.x is None:
        pytest.skip("no solution to seed a sigma0")
    enc = setcover.tokens().encode(np.asarray(ok.x))
    keep = np.arange(setcover.tokens().n_tokens)[: int(0.8 * setcover.tokens().n_tokens)]
    sigma0 = {int(t): int(enc[t]) for t in keep}
    ra = run_attempt(setcover, model, top, seed=6, sigma0=sigma0)
    rb = run_attempt(setcover, model, matched, seed=6, sigma0=sigma0)
    assert_sound(setcover, ra)
    assert_sound(setcover, rb)
    assert rb.stats["levels"] <= ra.stats["levels"], (ra.stats["levels"], rb.stats["levels"])


# ---------------------------------------------------------------------------
# 5. the exact one-token reference sampler
# ---------------------------------------------------------------------------
def test_exact_one_token_reveals_one_token_per_network_call(setcover, model):
    """``exact_one_token``: one prediction per level, one token revealed per prediction."""
    base = solver_free_config()
    cfg = small_cfg(base.replace(controller=base.controller.replace(
        lp_schedule="never", proposal=base.controller.proposal.replace(reveal_policy="exact_one_token"))))
    res = run_attempt(setcover, model, cfg, seed=3)
    assert_sound(setcover, res)
    s = res.stats
    assert s["max_block_size"] == 1, "the exact sampler must never reveal two tokens at once"
    assert s["model_calls"] + s["cache_hits"] == s["levels"], "one prediction per level"
    assert s["blocks_rejected"] == 0, s          # nothing can reject a single sound fixing here
    assert s["model_calls"] + s["cache_hits"] == s["n_revealed_by_model"]
    assert s["levels"] <= setcover.tokens().n_tokens


# ---------------------------------------------------------------------------
# 6. conflict-constrained assignment (categorical tokens)
# ---------------------------------------------------------------------------
def test_conflict_assignment_is_sound_over_seeds(model):
    """Three decode seeds on a friendly conflict instance: soundness, plus a diagnostic.

    The printed rates show how often the reverse process alone produces a feasible complete assignment (``lp_schedule
    = 'never'``), next to the full controller.
    """
    import conflict_gen as conflict
    inst = conflict.sample_conflict(2, "friendly", "small")
    base = solver_free_config()
    cfg_full = small_cfg(base)
    cfg_raw = small_cfg(base.replace(controller=base.controller.replace(lp_schedule="never")))
    report = {}
    for name, cfg in (("controller", cfg_full), ("no-LP", cfg_raw)):
        found = raw = 0
        for seed in range(3):
            res = run_attempt(inst, model, cfg, seed=seed, deadline_s=8.0)
            assert_sound(inst, res)
            found += int(res.status == PASS)
            raw += int(bool(res.stats["raw_decoded_feasible"]))
        report[name] = (found / 3.0, raw / 3.0)
    print(f"conflict friendly/small (n={inst.n}, tokens={inst.tokens().n_tokens}): "
          f"feasibility rate {report['controller'][0]:.2f} with the controller, "
          f"{report['no-LP'][0]:.2f} without the LP check "
          f"(raw decoded feasible {report['no-LP'][1]:.2f})")


# ---------------------------------------------------------------------------
# 7. the denoiser's output on visible tokens is never read
# ---------------------------------------------------------------------------
def test_nan_log_probs_on_visible_tokens_change_nothing(setcover, model):
    """Poisoning every VISIBLE token's candidates with NaN must not change the run.

    The loss never supervises visible tokens, so their outputs are
    meaningless. The controller must never read them.  Same seed, same result,
    bit for bit.
    """
    base = solver_free_config()
    cfg = small_cfg(base.replace(controller=base.controller.replace(lp_schedule="never")))
    clean = run_attempt(setcover, model, cfg, seed=5)

    original = model.log_probs

    def poisoned(batch, logits=None):
        lp = original(batch, logits)
        visible = ~batch.tok_masked[batch.cand_tok]
        out = lp.clone()
        out[visible] = float("nan")
        return out

    model.log_probs = poisoned
    try:
        dirty = run_attempt(setcover, model, cfg, seed=5)
    finally:
        model.log_probs = original

    assert_sound(setcover, dirty)
    assert dirty.status == clean.status
    assert np.array_equal(np.asarray(dirty.state.fixed), np.asarray(clean.state.fixed))
    assert np.array_equal(np.asarray(dirty.x), np.asarray(clean.x))
    assert dirty.stats["levels"] == clean.stats["levels"]


def test_objective_guidance_moves_mass_towards_cheaper_values(setcover, model):
    """``guidance_signal='objective'``: with eta > 0 every masked token's probability of its costlier
    value can only go down (set cover: value 1 costs c_i > 0). Eta = 0 leaves the proposal unchanged."""
    base = small_cfg(solver_free_config())
    static, lp_root, fc = prepared(setcover, base)
    st = PartialState(setcover, setcover.tokens())
    dists = {}
    for eta in (0.0, 3.0):
        pc = base.controller.proposal.replace(guidance_signal="objective", guidance_eta=eta)
        p = Proposer(model, static, pc, fc, "cpu", Timers(), K=int(base.diffusion.K), lp_root=lp_root)
        dists[eta] = p.proposal_distribution(p.predict([st])[0], st)
    ref = Proposer(model, static, base.controller.proposal, fc, "cpu", Timers(), K=int(base.diffusion.K),
                   lp_root=lp_root)
    plain = ref.proposal_distribution(ref.predict([st])[0], st)
    assert np.allclose(dists[0.0], plain)
    vals = setcover.tokens().cand_values
    one = vals.astype(float) == 1.0
    assert np.all(dists[3.0][one] <= dists[0.0][one] + 1e-12)
    assert (dists[3.0][one] < dists[0.0][one] - 1e-6).any()


def test_cover_index_selects_only_covering_rows_over_binary_tokens(model):
    """Qualifying rows: >= or = with b > 0, positive coefficients, binary token variables only."""
    inst = Instance.from_rows("cov", [
        ({0: 1.0, 1: 1.0, 2: 1.0}, ">=", 1.0),        # 0: covering row -> yes
        ({0: 1.0, 1: -1.0}, ">=", 0.0),               # 1: negative coefficient, b = 0 -> no
        ({0: 1.0, 1: 1.0}, "<=", 1.0),                # 2: packing row -> no
        ({2: 1.0, 3: 1.0}, "==", 1.0),                # 3: partition row -> yes
        ({3: 1.0, 4: 2.0}, ">=", 1.0),                # 4: x4 is continuous -> no
    ], c=[1.0, 2.0, 3.0, 4.0, 1.0], lb=[0.0] * 5, ub=[1.0] * 5, is_int=[True] * 4 + [False])
    cfg = small_cfg(solver_free_config())
    static, lp_root, fc = prepared(inst, cfg)
    pc = cfg.controller.proposal.replace(cover_decisions=4, cover_max_support=3)
    p = Proposer(model, static, pc, fc, "cpu", Timers(), K=int(cfg.diffusion.K), lp_root=lp_root)
    assert p._cover["rows"].tolist() == [0, 3]


def test_cover_decision_sets_exactly_one_supporter_of_a_critical_row(model):
    """An unsatisfied covering row with 2..cover_max_support free supporters gets ONE of them set to
    1 by the chain (then propagation may do the rest). A satisfied row is left alone."""
    inst = Instance.from_rows("cov2", [
        ({0: 1.0, 1: 1.0, 2: 1.0}, ">=", 1.0),        # critical: 3 free supporters
        ({3: 1.0, 4: 1.0}, ">=", 1.0),                # critical: 2 supporters
    ], c=[1.0, 2.0, 3.0, 1.0, 5.0], lb=[0.0] * 5, ub=[1.0] * 5, is_int=[True] * 5)
    cfg = small_cfg(solver_free_config())
    static, lp_root, fc = prepared(inst, cfg)
    pc = cfg.controller.proposal.replace(cover_decisions=8, cover_max_support=3)
    p = Proposer(model, static, pc, fc, "cpu", Timers(), K=int(cfg.diffusion.K), lp_root=lp_root)
    st = PartialState(inst, inst.tokens())
    probs = p.proposal_distribution(p.predict([st])[0], st)
    block, confs, _, pruned = p._cover_decisions(probs, st, Propagator(inst), np.random.default_rng(0), 8)
    assert len(block) == 2 and len(confs) == 2 and pruned == 0
    assert all(0.0 <= c <= 1.0 for c in confs)
    x, _ = st.partial_vector()
    assert x[0] + x[1] + x[2] >= 1 and x[3] + x[4] >= 1
    assert sum(st.lb_work[[0, 1, 2]] >= 1) == 1 and sum(st.lb_work[[3, 4]] >= 1) == 1
    # nothing is critical any more
    assert p._cover_decisions(probs, st, Propagator(inst), np.random.default_rng(1), 8)[0] == []


def test_cover_hook_resolves_a_row_before_its_supporter_is_drawn(model):
    """The in-block hook: before token t is drawn, every critical cover row containing t is
    resolved, so the row can never be left with one supporter for propagation to force."""
    inst = Instance.from_rows("cov3", [({0: 1.0, 1: 1.0, 2: 1.0, 3: 1.0}, ">=", 1.0)],
                              c=[1.0, 2.0, 3.0, 4.0], lb=[0.0] * 4, ub=[1.0] * 4, is_int=[True] * 4)
    cfg = small_cfg(solver_free_config())
    static, lp_root, fc = prepared(inst, cfg)
    pc = cfg.controller.proposal.replace(cover_decisions=8, cover_max_support=2)
    p = Proposer(model, static, pc, fc, "cpu", Timers(), K=int(cfg.diffusion.K), lp_root=lp_root)
    st, prop = PartialState(inst, inst.tokens()), Propagator(inst)
    probs = p.proposal_distribution(p.predict([st])[0], st)
    # 4 supporters: not critical yet (cover_max_support = 2)
    assert p._cover_hook(0, probs, st, prop, np.random.default_rng(0))[0] == []
    # the model zeroes two of them: 2 supporters left, the hook resolves the row before drawing x2
    assert prop.try_block(st, [(0, 0), (1, 0)])[0].status != "PRUNE"
    block, confs, _, _ = p._cover_hook(2, probs, st, prop, np.random.default_rng(0))
    assert len(block) == 1 and block[0][0] in (2, 3)
    assert st.lb_work[2] + st.lb_work[3] == 1.0


def test_cover_decisions_are_sound_and_happen_on_a_real_chain(setcover, model):
    base = small_cfg(solver_free_config())
    for inblk in (True, False):
        cfg = base.replace(controller=base.controller.replace(
            lp_witness_min_fixed_frac=1.0,
            proposal=base.controller.proposal.replace(cover_decisions=8, cover_max_support=4,
                                                      reveal_policy="binomial_random",
                                                      in_block_propagation=inblk)))
        made = 0
        for seed in range(4):
            res = run_attempt(setcover, model, cfg, seed=seed)
            assert_sound(setcover, res)
            made += res.stats["cover_decisions"]
        assert made > 0, f"no cover decision was ever made (in_block_propagation={inblk})"


class _ScriptedProposer:
    """Stands in for :class:`Proposer` in `_Attempt.propose_once`: each call applies the next
    scripted ``(pairs, cover_tokens)`` block through `try_block`, exactly as `build_block` does."""

    model_calls = cache_hits = 0

    def __init__(self, script):
        self.script = list(script)

    def build_block(self, pred, state, propagator, n_reveal, rng):
        from cgmde.controller.propose import BlockProposal
        pairs, cover = self.script.pop(0)
        ev, mark = propagator.try_block(state, pairs)
        assert ev.status != "PRUNE"
        return BlockProposal(list(pairs), mark, [0.5] * len(pairs), ev, 0, len(cover), tuple(cover))


def _provenance_attempt(model, monkeypatch) -> tuple[Instance, AttemptResult]:
    """A scripted chain on x0+x1+x2 >= 1, x3+x4 >= 1 that exercises every provenance case:
    cover then remask then model (-> model), and cover then remask then IMPLIED (-> implied)."""
    from cgmde.controller import decode as decode_mod
    from cgmde.status import Evidence
    inst = Instance.from_rows("prov", [({0: 1.0, 1: 1.0, 2: 1.0}, ">=", 1.0), ({3: 1.0, 4: 1.0}, ">=", 1.0)],
                              c=[1.0, 2.0, 4.0, 8.0, 16.0], lb=[0.0] * 5, ub=[1.0] * 5, is_int=[True] * 5)
    one = {t: int(np.nonzero(inst.tokens().cand_values[inst.tokens().offsets[t]:
                                                        inst.tokens().offsets[t + 1]] == 1.0)[0][0])
           for t in range(5)}
    zero = {t: 1 - one[t] for t in range(5)}
    cfg = small_cfg(solver_free_config())
    static, _, _ = prepared(inst, cfg)
    script = [([(3, one[3])], [3]),                      # cover: x3 = 1
              ([(0, one[0])], []),                       # model: x0 = 1
              ([(3, one[3])], []),                       # (after freeing 0 and 3) model: x3 = 1
              ([(1, one[1])], [1]),                      # cover: x1 = 1
              ([(4, zero[4])], []),                      # model: x4 = 0
              ([(0, zero[0]), (2, zero[2])], [])]        # (after freeing 1) model: x0 = x2 = 0 -> x1 forced
    budget = Budget(10.0)
    att = decode_mod._Attempt(inst, static, _ScriptedProposer(script), Propagator(inst), None,
                              cfg.controller, {}, None, budget, 10.0, np.random.default_rng(0), Timers(),
                              None, int(cfg.diffusion.K))
    att.initialise()
    grid = np.array([64, 32, 0])
    free = []
    monkeypatch.setattr(decode_mod, "select_remask_tokens", lambda *a, **k: free)

    def step(expect_src):
        assert att.propose_once(None, 1) == (None, True)
        for t, v in expect_src.items():
            assert att.token_source[t] == v, (t, att.token_source.tolist())
    step({3: decode_mod.SOURCE_COVER})
    step({0: decode_mod.SOURCE_MODEL})
    free[:] = [0, 3]
    assert att.remask(grid) is not None
    step({3: decode_mod.SOURCE_MODEL})                   # cover -> freed -> model: model
    step({1: decode_mod.SOURCE_COVER})
    step({4: decode_mod.SOURCE_MODEL})
    free[:] = [1]
    assert att.remask(grid) is not None
    step({0: decode_mod.SOURCE_MODEL, 2: decode_mod.SOURCE_MODEL})
    res = att.finish(UNKNOWN, None, None, Evidence(UNKNOWN))
    return inst, res


def test_token_source_follows_the_last_proposal_through_remask(model, monkeypatch):
    from cgmde.controller import decode as decode_mod
    inst, res = _provenance_attempt(model, monkeypatch)
    st = res.state
    assert st.all_fixed()
    assert st.decision.tolist() == [True, False, True, True, True], "x1 must end up implied"
    # x1's entry is stale (cover), which is why it is only read where `decision` is set
    assert res.token_source.tolist() == [decode_mod.SOURCE_MODEL, decode_mod.SOURCE_COVER,
                                         decode_mod.SOURCE_MODEL, decode_mod.SOURCE_MODEL,
                                         decode_mod.SOURCE_MODEL]
    assert res.stats["rollbacks"] == 2


def test_decode_samples_provenance_split_is_exact_after_remask(model, monkeypatch):
    """`decode_samples` counts x3 (decided by cover, remasked, re-decided by the model) as MODEL and
    x1 (decided by cover, remasked, then forced by propagation) as IMPLIED."""
    from cgmde.controller import decode as decode_mod
    from cgmde.eval.run import decode_samples
    inst, res = _provenance_attempt(model, monkeypatch)
    res.stats.update(lp_prunes=3)
    monkeypatch.setattr(decode_mod, "decode_attempt", lambda *a, **k: res)
    r = decode_samples(inst, 1, model=model, cfg=small_cfg(solver_free_config()), device="cpu", seed=0)
    assert (r["model_ones"], r["model_cost"]) == ([1], [8.0])          # x3
    assert (r["cover_ones"], r["cover_cost"]) == ([0], [0.0])
    assert (r["implied_ones"], r["implied_cost"]) == ([1], [2.0])      # x1
    assert r["rollbacks"] == [2] and r["lp_prunes"] == [3]


class _ScriptedLP:
    """Stands in for :class:`ResidualLP` in `_Attempt.lp_check`: returns the scripted evidence in order."""

    def __init__(self, evidence):
        self.evidence = list(evidence)
        self.x = None

    def check(self, lb, ub, tau, time_limit, n_fixed=0, restricted_domains=False):
        return self.evidence.pop(0)


def test_token_source_through_an_lp_prune_and_the_lp_witness_exit(model, monkeypatch):
    """The two paths the remask test does not reach: a block rolled back by an LP PRUNE leaves a
    stale entry that the token's next proposal overwrites, and an LP witness that ends the chain
    on a block with a cover decision keeps that decision's source (the block never reaches the
    commit, so `cover_decisions` misses it while `cover_ones` does not)."""
    from cgmde.controller import decode as decode_mod
    from cgmde.eval.run import decode_samples
    from cgmde.status import PRUNE, Evidence
    inst = Instance.from_rows("prov_lp", [({0: 1.0, 1: 1.0, 2: 1.0}, ">=", 1.0), ({3: 1.0, 4: 1.0}, ">=", 1.0)],
                              c=[1.0, 2.0, 4.0, 8.0, 16.0], lb=[0.0] * 5, ub=[1.0] * 5, is_int=[True] * 5)
    tk = inst.tokens()
    one = {t: int(np.nonzero(tk.cand_values[tk.offsets[t]:tk.offsets[t + 1]] == 1.0)[0][0]) for t in range(5)}
    cfg = small_cfg(solver_free_config())
    cfg = cfg.replace(controller=cfg.controller.replace(lp_schedule="every_block", lp_witness_min_fixed_frac=0.0,
                                                        lp_witness_period=1))
    static, _, _ = prepared(inst, cfg)
    script = [([(3, one[3])], [3]),                      # cover: x3 = 1, refuted by the LP
              ([(3, one[3])], []),                       # model: x3 = 1, committed
              ([(1, one[1])], [1])]                      # cover: x1 = 1, the LP witness ends the chain
    witness = np.array([0.0, 1.0, 0.0, 1.0, 0.0])
    lp = _ScriptedLP([Evidence(PRUNE, reason="scripted"), Evidence(UNKNOWN),
                      Evidence(PASS, reason="scripted", witness=witness)])
    att = decode_mod._Attempt(inst, static, _ScriptedProposer(script), Propagator(inst), lp,
                              cfg.controller, {}, None, Budget(10.0), 10.0, np.random.default_rng(0), Timers(),
                              None, int(cfg.diffusion.K))
    att.initialise()
    assert att.propose_once(None, 1) == (None, False)
    assert att.state.fixed[3] < 0 and att.token_source[3] == decode_mod.SOURCE_COVER, "rolled back, stale entry"
    assert att.propose_once(None, 1) == (None, True)
    assert att.token_source[3] == decode_mod.SOURCE_MODEL
    res, accepted = att.propose_once(None, 1)
    assert accepted and res is not None and res.stats["solution_source"] == "lp_witness"
    assert res.token_source[1] == decode_mod.SOURCE_COVER and res.token_source[3] == decode_mod.SOURCE_MODEL
    assert res.stats["lp_prunes"] == 1 and res.stats["cover_decisions"] == 0
    assert res.state.decision.tolist() == [False, True, False, True, False]

    monkeypatch.setattr(decode_mod, "decode_attempt", lambda *a, **k: res)
    r = decode_samples(inst, 1, model=model, cfg=cfg, device="cpu", seed=0)
    assert r["objectives"] == [10.0]
    assert (r["model_ones"], r["model_cost"]) == ([1], [8.0])          # x3: cover, refuted, model
    assert (r["cover_ones"], r["cover_cost"]) == ([1], [2.0])          # x1: in the witness block
    assert (r["implied_ones"], r["implied_cost"]) == ([0], [0.0])
    assert r["cover_decisions"] == 0 and r["lp_prunes"] == [1] and r["rollbacks"] == [0]


def test_guidance_and_confidence_orders(setcover, model):
    """The tilt and every confidence order stay well formed."""
    base = solver_free_config()
    static, lp_root, fc = prepared(setcover, base)
    timers = Timers()
    state = PartialState(setcover)
    Propagator(setcover).propagate(state)
    T = state.n_tokens

    plain = Proposer(model, static, base.controller.proposal, fc, "cpu", timers,
                     K=int(base.diffusion.K), lp_root=lp_root)
    pred = plain.predict([state])[0]
    p0 = plain.proposal_distribution(pred, state)

    tilted_cfg = base.controller.proposal.replace(guidance_eta=2.0, guidance_clip=5.0, temperature=0.7)
    tilted = Proposer(model, static, tilted_cfg, fc, "cpu", timers, K=int(base.diffusion.K), lp_root=lp_root)
    p1 = tilted.proposal_distribution(tilted.predict([state])[0], state)
    assert np.all(np.isfinite(p1)) and np.all(p1 >= 0)
    for t in range(T):
        o0, o1 = static.tok_offsets[t], static.tok_offsets[t + 1]
        assert p1[o0:o1].sum() == pytest.approx(1.0)
    assert not np.allclose(p0, p1), "eta = 2 and T = 0.7 must move the proposal"

    rng = np.random.default_rng(0)
    for conf in ("top_prob", "entropy", "gumbel_top_prob"):
        pr = Proposer(model, static, base.controller.proposal.replace(confidence=conf), fc, "cpu",
                      timers, K=int(base.diffusion.K))
        o = pr.order(pred, state, rng)
        assert np.array_equal(np.sort(o), state.masked_tokens())
    # the two model-law samplers use a uniform random permutation instead
    pr = Proposer(model, static, base.controller.proposal.replace(reveal_policy="binomial_random"),
                  fc, "cpu", timers, K=int(base.diffusion.K))
    o1 = pr.order(pred, state, np.random.default_rng(1))
    o2 = pr.order(pred, state, np.random.default_rng(2))
    assert np.array_equal(np.sort(o1), state.masked_tokens()) and not np.array_equal(o1, o2)
    # the block cap and the reveal count
    assert pr.block_cap == max(base.controller.proposal.block_cap_abs,
                               math.ceil(base.controller.proposal.block_cap_frac * T))
    assert 1 <= pr.reveal_count(T, 64, 32, np.random.default_rng(0)) <= min(T, pr.block_cap)
    assert pr.reveal_count(0, 64, 0, np.random.default_rng(0)) == 0


def test_predict_is_cached_and_sanitised(setcover, model):
    """``predict`` caches unchanged states and never returns NaN or a visible-token score."""
    cfg = small_cfg(solver_free_config())
    static, lp_root, fc = prepared(setcover, cfg)
    timers = Timers()
    proposer = Proposer(model, static, cfg.controller.proposal, fc, "cpu", timers,
                        K=int(cfg.diffusion.K), lp_root=lp_root)
    state = PartialState(setcover)
    Propagator(setcover).propagate(state)
    p1 = proposer.predict([state])[0]
    assert proposer.model_calls == 1 and proposer.cache_hits == 0
    p2, p3 = proposer.predict([state, state])
    assert proposer.model_calls == 1 and proposer.cache_hits == 2          # unchanged state
    assert p2.from_cache and p3.from_cache
    assert not np.isnan(p1.log_p).any()
    prob = proposer.proposal_distribution(p1, state)
    assert np.all(np.isfinite(prob)) and np.all(prob >= 0.0)
    for t in range(state.n_tokens):
        o0, o1 = static.tok_offsets[t], static.tok_offsets[t + 1]
        assert prob[o0:o1].sum() == pytest.approx(1.0)
    # fixing a token changes the key, so a new call happens, and the now-visible
    # token has no score at all
    state.fix(0, 1, True, {"decision": 0})
    p4 = proposer.predict([state])[0]
    assert proposer.model_calls == 2
    o0, o1 = static.tok_offsets[0], static.tok_offsets[1]
    assert np.all(np.isneginf(p4.log_p[o0:o1]))
    assert p4.top_prob[0] == 0.0 and p4.entropy[0] == 0.0
    assert proposer.proposal_distribution(p4, state)[o0:o1].sum() == 0.0
