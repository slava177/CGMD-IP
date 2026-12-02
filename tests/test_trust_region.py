"""The trust-region search around a chain sample (CGMD-IP + TR).

`cgmde/search/trust_region.py` (selection, the one-row region, the solver step) and the arm
`chain_trust_region` of `cgmde/eval/run.py`. Tiny instances on CPU. The brute-force check reuses the
enumerator of tests/test_solver_scip.py.
"""
import itertools
import math

import numpy as np
import pytest

from cgmde.search.trust_region import (PS_PRESETS, TR_BASES, TrustRegion, TrustRegionParams,
                                      TrustRegionSolver, binary_mask, region_fields, round_count,
                                      select_centred, trust_region_search)
from cgmde.generators import ecole_gen as ES
from cgmde.instance import Instance
from cgmde.solver.scip import SCIPSolver, SolveResult
from test_solver_scip import brute_force, gapped_instance, mixed_instance, random_tiny


def select_by_score(p1, elig, k0, k1):
    """A region from scores: I1 = the top-`k1` eligible variables by (-p, index), I0 = the bottom-`k0`
    by (p, index) among the rest (sorted, disjoint). Builds regions for the solver-step tests."""
    idx = np.flatnonzero(np.asarray(elig, bool)).astype(np.int64)
    p = np.asarray(p1, dtype=np.float64)
    k1 = min(max(int(k1), 0), idx.size)
    desc = idx[np.lexsort((idx, -p[idx]))]
    I1 = np.sort(desc[:k1])
    rest = np.setdiff1d(idx, I1, assume_unique=True)
    k0 = min(max(int(k0), 0), rest.size)
    I0 = np.sort(rest[np.lexsort((rest, p[rest]))][:k0])
    return I0.astype(np.int64), I1.astype(np.int64)


def tiny_model(hidden=32):
    from cgmde.config import solver_free_config
    from cgmde.features import FeatureConfig, feature_widths
    from cgmde.model.denoiser import Denoiser, DenoiserConfig
    cfg = solver_free_config()
    cfg = cfg.replace(model=cfg.model.replace(hidden=hidden, layers=2, head_hidden=hidden))
    w = feature_widths(FeatureConfig())
    model = Denoiser(DenoiserConfig(F_var=w["F_var"], F_con=w["F_con"], F_edge=w["F_edge"],
                                    F_cand=w["F_cand"], F_global=w["F_global"],
                                    hidden=hidden, layers=2, head_hidden=hidden), init_seed=0).eval()
    return model, cfg


def context(inst, model, cfg):
    from cgmde.features import build_static, root_lp
    lp_root = root_lp(inst)
    static = build_static(inst, cfg.model.feature_config(), *lp_root)
    return {"model": model, "cfg": cfg, "device": "cpu", "static": static, "lp_root": lp_root}


@pytest.fixture
def one_thread():
    torch = pytest.importorskip("torch")
    n = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(n)


def probe_instance():
    """A set-cover instance (40 x 80, seed 3) and its proved optimum."""
    inst = ES.sample("setcover", 3, "default", n_rows=40, n_cols=80, density=0.1)
    s = SCIPSolver(inst)
    try:
        r = s.solve(10.0)
    finally:
        s.close()
    assert r.status == "optimal"
    return inst, r.x.copy(), float(r.obj)


def check_arm_soundness(inst, r, pre=0.0):
    """Every returned x verified on the ORIGINAL instance. The trace is strictly improving, on the
    arm's clock (at or after `pre`) and within the wall."""
    if r.x is not None:
        ok, info = inst.verify(r.x)
        assert ok, info
        assert abs(info["objective"] - r.objective) <= 1e-9
        assert r.trace and abs(r.trace[-1][1] - r.objective) <= 1e-6
    objs = [o for _, o in r.trace]
    ts = [t for t, _ in r.trace]
    assert all(b < a for a, b in zip(objs, objs[1:])), objs
    assert ts == sorted(ts)
    assert all(pre - 1e-9 <= t <= r.wall + 1e-6 for t in ts), (pre, ts, r.wall)


# --------------------------------------------------------------------------- 1. selection
def test_counts_presets_and_rounding():
    assert round_count(0.07 * 100) == 7 and math.ceil(0.07 * 100) == 8     # why never ceil
    pr = TrustRegionParams(units="frac", k0=0.07, k1=0.0, delta=0.025)
    assert pr.counts(100) == (7, 0)
    assert pr.delta_count(600) == 15 and pr.delta_count(400) == 10
    for name, (k0, k1, d) in PS_PRESETS.items():
        pp = TrustRegionParams(preset=name)
        pp.validate("chain_trust_region")
        assert pp.counts(1500) == (k0, k1) and pp.delta_count(123) == d
    assert TrustRegionParams(preset="IS").counts(1500) == (300, 300)
    assert TrustRegionParams(preset="CA").counts(1500) == (400, 0)
    # the IS / CA rule Delta = 0.025 |I| reproduces the published radii
    assert TrustRegionParams(units="frac", k0=0.2, k1=0.2, delta=0.025).delta_count(600) == 15


def test_binary_mask_excludes_continuous_and_general_integers():
    assert binary_mask(mixed_instance()).tolist() == [True, False, False]
    assert binary_mask(gapped_instance()).tolist() == [False, True]
    fixed = Instance.from_rows("f", [({0: 1, 1: 1}, ">=", 1)], c=[1, 1], lb=[0, 1], ub=[0, 1])
    assert binary_mask(fixed).tolist() == [True, True]                  # fixed binaries stay eligible


def test_select_centred_ranks_within_the_centre_and_clips():
    x = np.array([1, 0, 1, 0, 0, 1], float)
    p = np.array([.9, .2, .6, .1, .7, .8])
    el = np.ones(6, bool)
    I0, I1 = select_centred(x, p, el, 2, 1)
    assert I0.tolist() == [1, 3] and I1.tolist() == [0]
    I0, I1 = select_centred(x, p, el, 99, 99)                           # clipped to |Z|, |O|
    assert I0.tolist() == [1, 3, 4] and I1.tolist() == [0, 2, 5]
    I0, I1 = select_centred(x, None, el, 6, 6)                          # local branching
    assert I0.tolist() == [1, 3, 4] and I1.tolist() == [0, 2, 5]
    with pytest.raises(ValueError):
        select_centred(x, None, el, 1, 1)


def test_group_members_get_their_candidate_probability():
    from cgmde.eval.run import marginals_from_log_probs
    from cgmde.features import FeatureConfig, build_static
    # x0..x2 a sum==1 group. X3 binary. X4 binary fixed at 0. X5 general integer. X6 continuous
    inst = Instance.from_rows("grp", [({0: 1, 1: 1, 2: 1}, "==", 1), ({3: 1, 5: 1, 6: 1}, ">=", 1),
                                      ({4: 1, 3: 1}, "<=", 1)],
                              c=[1, 2, 3, 1, 1, 1, 1], lb=[0] * 7, ub=[1, 1, 1, 1, 0, 3, 5],
                              is_int=[True] * 6 + [False], groups=[np.array([0, 1, 2])])
    static = build_static(inst, FeatureConfig())
    tk = static.tokens
    assert tk.kind.tolist()[0] == 1                                     # the group token
    probs = {0: [0.2, 0.5, 0.3]}
    lp = np.zeros(static.cand_tok.size)
    for t in range(tk.n_tokens):
        sel = np.flatnonzero(static.cand_tok == t)
        q = np.array(probs.get(t, np.linspace(1, 2, sel.size) / np.linspace(1, 2, sel.size).sum()))
        lp[sel] = np.log(q)
    p1 = marginals_from_log_probs(inst, static, lp, static.cand_tok)
    assert p1[:3] == pytest.approx([0.2, 0.5, 0.3])
    t3 = tk.var_token[3]
    q3 = np.exp(lp[static.cand_tok == t3])
    assert p1[3] == pytest.approx(q3[1] / q3.sum())                     # value-1 candidate
    assert p1[4] == 0.0                                                 # domain {0}: never 1
    assert np.isnan(p1[5]) and np.isnan(p1[6])


def test_params_validation():
    ok = [TrustRegionParams(preset="IS"),
          TrustRegionParams(units="frac", k0=0.267, k1=0, delta=0.025),
          TrustRegionParams(k0=400, k1=5, delta=1, emphasis="default"),
          TrustRegionParams(preset="CA", chain_samples=4, chain_cap=0.6),
          TrustRegionParams(units="frac", k0=0.5, k1=0.01, delta=0, emphasis="default")]
    for p in ok:
        p.validate("chain_trust_region")
    bad = [TrustRegionParams(),                                              # no region
           TrustRegionParams(preset="IS", k0=3),                             # both
           TrustRegionParams(preset="XX"),
           TrustRegionParams(k0=1.5, k1=0, delta=1),                         # not a count
           TrustRegionParams(units="frac", k0=2, k1=0, delta=0.1),           # not a fraction
           TrustRegionParams(preset="IS", units="frac"),                     # a preset gives counts
           TrustRegionParams(preset="IS", emphasis="loud"),
           TrustRegionParams(preset="IS", chain_share=0.6, chain_cap=0.5),
           TrustRegionParams(preset="IS", chain_samples=0),
           TrustRegionParams(preset="IS", rank="none"),
           TrustRegionParams(preset="IS", chain_mode="optimize"),
           TrustRegionParams(preset="IS", marginals="other")]
    for p in bad:
        with pytest.raises(ValueError):
            p.validate("chain_trust_region")
    with pytest.raises(ValueError):
        TrustRegionParams(preset="IS").validate("no_such_arm")
    assert set(TR_BASES) == {"chain_trust_region"}


# --------------------------------------------------------------------------- 2. the region restricts
def test_the_region_really_restricts_and_release_recovers_the_optimum():
    inst, x_opt, opt = probe_instance()
    el = binary_mask(inst)
    ones, zeros = np.flatnonzero(x_opt > .5), np.flatnonzero(x_opt < .5)
    for centre in (_flip(x_opt, ones[:3], zeros[:2]), _flip(x_opt, [], zeros[:3])):
        I0, I1 = select_centred(centre, None, el, inst.n, inst.n)
        tr = TrustRegion(I0, I1, 2, int(el.sum()))
        assert tr.distance(x_opt) >= 3 and tr.distance(centre) == 0
        r = trust_region_search(inst, 3.0, 0, tr=tr, warm=None, release=False)
        check_arm_soundness(inst, r)
        st = r.info["realised"]["stages"]
        assert [s["phase"] for s in st] == ["tr"]
        assert st[0]["status"] == "infeasible" or st[0]["objective"] >= opt - 1e-9
        assert all(s["tr_distance"] is None or s["tr_distance"] <= tr.delta for s in st)
        assert r.objective is None or r.objective >= opt - 1e-9
        assert r.info["scip_status"].startswith("restricted:")
        assert r.dual_bound == -np.inf                                   # never from the region phase
        rel = trust_region_search(inst, 5.0, 0, tr=tr, warm=None, release=True)
        check_arm_soundness(inst, rel)
        st = rel.info["realised"]["stages"]
        assert st[0]["phase"] == "tr" and st[-1]["phase"] == "unconstrained"
        assert rel.objective == pytest.approx(opt)
        assert rel.info["scip_status"] == "optimal" and rel.info["realised"]["tr_closed"] is True
        # the region phase's own value stays readable from the same row
        assert rel.info["realised"]["tr_phase_status"] == st[0]["status"]
        assert rel.info["realised"]["tr_phase_objective"] == st[0]["objective"]
        assert rel.info["realised"]["tr_phase_seconds"] == st[0]["wall"]
        assert rel.dual_bound == pytest.approx(opt)


def _flip(x, to_zero, to_one):
    y = np.asarray(x, float).copy()
    y[np.asarray(to_zero, dtype=np.int64)] = 0.0
    y[np.asarray(to_one, dtype=np.int64)] = 1.0
    return y


def test_empty_region_is_the_unrestricted_problem():
    inst, _, opt = probe_instance()
    tr = TrustRegion(np.zeros(0, np.int64), np.zeros(0, np.int64), 0, inst.n)
    r = trust_region_search(inst, 3.0, 0, tr=tr, warm=None)
    assert r.objective == pytest.approx(opt)
    assert [s["phase"] for s in r.info["realised"]["stages"]] == ["unconstrained"]
    assert r.info["realised"]["tr_closed"] is None


# --------------------------------------------------------------------------- 3. brute force
def test_region_optimum_matches_brute_force_on_random_tiny_instances():
    rng = np.random.default_rng(20261001)
    n_cmp = n_inf = 0
    for k in range(60):
        inst = random_tiny(rng, k)
        el = np.flatnonzero(binary_mask(inst))
        if el.size == 0:
            continue
        x_hat = rng.integers(0, 2, size=inst.n).astype(float)
        sel = el[rng.random(el.size) < 0.7]
        if sel.size == 0:
            sel = el[:1]
        I0 = np.sort(sel[x_hat[sel] < .5])
        I1 = np.sort(sel[x_hat[sel] > .5])
        delta = int(rng.integers(0, 3))
        tr = TrustRegion(I0, I1, delta, el.size)
        # brute force: every assignment of I within the region, the rest enumerated by brute_force
        best = None
        for vals in itertools.product((0.0, 1.0), repeat=sel.size):
            a = np.zeros(inst.n)
            a[sel] = vals
            if a[I0].sum() + (1 - a[I1]).sum() > delta:
                continue
            lb, ub = inst.lb.copy(), inst.ub.copy()
            lb[sel] = ub[sel] = vals
            o, _ = brute_force(inst, lb, ub)
            if o is not None and (best is None or o < best):
                best = o
        s = TrustRegionSolver(inst)
        try:
            s.set_trust_region(tr)
            res = s.solve(2.0)
        finally:
            s.close()
        if res.status == "infeasible":
            assert best is None, (inst.name, best)
            n_inf += 1
        if best is None:
            assert res.status not in ("optimal", "feasible")
            continue
        if res.status == "unresolved":
            continue
        assert res.status == "optimal", (inst.name, res.status)
        assert res.obj == pytest.approx(best, abs=1e-5 * max(1.0, abs(best)))
        assert tr.contains(res.x)
        ok, _ = inst.verify(res.x)                                       # the ORIGINAL instance
        assert ok
        n_cmp += 1
    assert n_cmp >= 20 and n_inf >= 3                                    # both sides exercised


# --------------------------------------------------------------------------- 4. warm starts
def test_warm_start_outside_the_region_is_rejected_and_the_centre_is_accepted():
    inst, x_opt, opt = probe_instance()
    el = binary_mask(inst)
    zeros = np.flatnonzero(x_opt < .5)
    centre = _flip(x_opt, [], zeros[:3])                                # a feasible cover, 3 extra ones
    ok, info = inst.verify(centre)
    assert ok
    I0, I1 = select_centred(centre, None, el, inst.n, inst.n)
    tr = TrustRegion(I0, I1, 2, int(el.sum()))
    out = trust_region_search(inst, 2.0, 0, tr=tr, warm=x_opt, release=False)
    assert out.info["realised"]["warm_accepted"] is False
    assert out.info["realised"]["warm_reason"] == "scip_check_failed"
    inn = trust_region_search(inst, 2.0, 0, tr=tr, warm=centre, release=False, t_offset=0.25)
    assert inn.info["realised"]["warm_accepted"] is True
    assert inn.trace[0][1] == pytest.approx(info["objective"]) and inn.trace[0][0] >= 0.25
    inn.wall += 0.25                                  # the caller puts its own time on the wall
    check_arm_soundness(inst, inn, pre=0.25)


def test_rejected_full_warm_start_with_continuous_part_is_retried_as_partial():
    inst = mixed_instance()                                              # optimum (0, 0, 2.5), 0.25
    r = trust_region_search(inst, 2.0, 0, tr=None, warm=np.array([0.0, 0.0, 1.0]))
    rr = r.info["realised"]
    assert rr["warm_retry"] == "partial" and rr["warm_accepted"] is True
    assert r.objective == pytest.approx(0.25)
    # a pure-integer instance never retries
    inst2, x_opt, _ = probe_instance()
    r2 = trust_region_search(inst2, 1.0, 0, tr=None, warm=np.zeros(inst2.n))
    assert r2.info["realised"]["warm_reason"] == "scip_check_failed"
    assert r2.info["realised"]["warm_retry"] is None


def test_general_integers_stay_free():
    inst = gapped_instance()                                             # x0 in {0, 2}, x1 binary
    el = binary_mask(inst)
    I0, I1 = select_by_score(np.array([np.nan, 0.1]), el, 1, 0)
    assert I0.tolist() == [1] and I1.size == 0
    tr = TrustRegion(I0, I1, 0, int(el.sum()))                          # x1 = 0 forced
    r = trust_region_search(inst, 1.0, 0, tr=tr, warm=None, release=False)
    assert r.objective == pytest.approx(0.0)                            # (0, 0): x0 = 2 needs x1 = 1
    assert r.x[1] == 0.0


# --------------------------------------------------------------------------- 5. the chain arm
def test_chain_best_sample_reproduces_decode_samples(one_thread):
    from cgmde.eval.run import chain_best_sample, decode_samples
    inst = ES.sample("setcover", 21, "default", n_rows=40, n_cols=80, density=0.1)
    model, cfg = tiny_model()
    ctx = context(inst, model, cfg)
    ch = chain_best_sample(inst, seed=3, k_max=4, share_s=60.0, cap_s=60.0, **ctx)
    ref = decode_samples(inst, 4, seed=3, **ctx)
    assert ch.objectives == ref["objectives"]
    feas = [o for o in ch.objectives if o is not None]
    assert feas and ch.best_obj == min(feas) and ch.n_complete == len(feas)
    assert ch.stop == "k_reached" and ch.n_started == 4
    assert ch.config_hash == ref["config_hash"]
    ok, info = inst.verify(ch.best_x)
    assert ok and info["objective"] == ch.best_obj
    # the share rule: once a sample exists, no new chain starts after the share
    ch1 = chain_best_sample(inst, seed=3, k_max=4, share_s=1e-6, cap_s=60.0, **ctx)
    assert ch1.n_started == 1 and ch1.stop == "share" and ch1.objectives == ref["objectives"][:1]


def test_chain_arm_improves_on_the_chain_and_falls_back_without_a_centre(one_thread):
    from cgmde.eval.run import _chain_trust_region
    arm = "chain_trust_region"
    inst = ES.sample("setcover", 21, "default", n_rows=40, n_cols=80, density=0.1)
    model, cfg = tiny_model()
    ctx = context(inst, model, cfg)
    trust = True
    params = TrustRegionParams(preset="CA")
    r = _chain_trust_region(arm, inst, 2.0, 0, params=params, **ctx)
    rr = r.info["realised"]
    check_arm_soundness(inst, r)
    assert rr["tr_centre_source"] == "chain_samples" and rr["chain_n_complete"] == 1
    assert r.objective <= rr["chain_best_obj"] + 1e-9
    assert rr["warm_accepted"] is True and rr["stages"][0]["phase"] == ("tr" if trust else "warm")
    assert r.trace[0][1] == pytest.approx(rr["chain_best_obj"])         # the chain's incumbent first
    assert rr["chain_seconds"] + sum(s["wall"] for s in rr["stages"]) <= r.wall + 1e-3
    assert r.info["timers"]["n_model"] >= 1                             # the chain's Timers
    if trust:
        assert rr["tr_k1"] == 0 and rr["tr_delta"] == 10 and rr["tr_clipped"] is True
        assert rr["tr_centre_obj"] == rr["chain_best_obj"] and rr["t_model_rank"] > 0
        assert 0.0 <= rr["tr_centre_agree"] <= 1.0
    # no time for a single chain: plain SCIP for the rest, flagged
    tight = TrustRegionParams(chain_share=1e-5, chain_cap=1e-5, preset="CA")
    f = _chain_trust_region(arm, inst, 1.0, 0, params=tight, **ctx)
    fr = f.info["realised"]
    assert fr["tr_centre_source"] == "none" and fr["fell_back_to_solver"] is True
    assert fr["chain_n_started"] == 0 and fr["chain_stop"] == "cap"
    assert [s["phase"] for s in fr["stages"]] == ["unconstrained"]
    check_arm_soundness(inst, f)


def _failing_attempts(monkeypatch, n_fail):
    """Make the first `n_fail` chains of the chain phase end without a solution (``x = None``)."""
    import cgmde.controller.decode as D
    real = getattr(D.decode_attempt, "_real", D.decode_attempt)        # never wrap a wrapper
    calls = {"n": 0}

    def attempt(*a, **k):
        res = real(*a, **k)
        calls["n"] += 1
        if calls["n"] <= n_fail:
            res.x = None
        return res
    attempt._real = real
    monkeypatch.setattr(D, "decode_attempt", attempt)
    return calls


def test_chain_phase_counts_complete_samples_not_chains_started(monkeypatch, one_thread):
    """chain_samples counts COMPLETE samples. A failed chain does not end the phase, the next one
    starts while the cap allows, and only no sample by the cap is a fallback."""
    from cgmde.eval.run import MIN_ATTEMPT_S, _chain_trust_region, chain_best_sample, decode_samples
    inst = ES.sample("setcover", 21, "default", n_rows=40, n_cols=80, density=0.1)
    model, cfg = tiny_model()
    ctx = context(inst, model, cfg)
    ref = decode_samples(inst, 3, seed=3, **ctx)["objectives"]
    assert all(o is not None for o in ref)
    _failing_attempts(monkeypatch, 1)
    ch = chain_best_sample(inst, seed=3, k_max=1, share_s=60.0, cap_s=60.0, **ctx)
    assert ch.n_started == 2 and ch.n_complete == 1 and ch.stop == "k_reached"
    assert ch.objectives == [None, ref[1]] and ch.best_obj == ref[1]   # chain i keeps its seed
    _failing_attempts(monkeypatch, 10 ** 6)                             # no chain ever completes
    cap = 0.4
    ch = chain_best_sample(inst, seed=3, k_max=1, share_s=0.1, cap_s=cap, **ctx)
    assert ch.n_complete == 0 and ch.best_x is None and ch.stop == "cap"
    assert ch.n_started >= 1 and ch.seconds >= cap - MIN_ATTEMPT_S
    # the arm: a failed first chain still gives a centre (chain_samples = 1)
    _failing_attempts(monkeypatch, 1)
    r = _chain_trust_region("chain_trust_region", inst, 4.0, 0, params=TrustRegionParams(preset="CA"), **ctx)
    rr = r.info["realised"]
    assert rr["chain_n_started"] == 2 and rr["chain_n_complete"] == 1
    assert rr["tr_centre_source"] == "chain_samples" and rr["fell_back_to_solver"] is False
    assert rr["chain_stop"] == "k_reached" and rr["stages"][0]["phase"] == "tr"
    check_arm_soundness(inst, r)


def test_a_stage_whose_incumbent_fails_verification_is_an_error_row(one_thread):
    """A SCIP stage whose stored incumbent fails `inst.verify` must surface as a ROW error carrying the phase and the verify reason (never a silent gap-1 row), with
    the solver's diagnostics (SCIP's own check, its objective, the integrality deviation) in the
    stage record. The other stages' verified incumbent, if any, stays on the result."""
    inst, _, opt = probe_instance()
    # every incumbent fails: the single `tr` stage errors
    bad = probe_instance()[0]
    bad.verify = lambda x, tau=None, **kw: (False, {"reason": "forced", "objective": 0.0})   # instance attribute shadows the method
    elig = binary_mask(bad)
    I0, I1 = select_by_score(np.linspace(0.0, 1.0, bad.n), elig, 2, 2)
    tr = TrustRegion(I0, I1, 4, int(elig.sum()))
    r = trust_region_search(bad, 2.0, 0, tr=tr, warm=None)
    assert r.status == "error" and not r.found and r.x is None and r.objective is None
    assert r.info["reason"].startswith("solver_incumbent_failed_verification:tr:forced:scip_check=")
    st = r.info["realised"]["stages"]
    assert st[0]["status"] == "error" and st[0]["verify"]["reason"] == "forced" and st[0]["n_sols"] >= 1
    assert st[0]["verify"]["scip_check"] is True                     # SCIP itself finds it feasible: the failure comes from our check
    assert st[0]["verify"]["n_non_finite"] == 0 and st[0]["verify"]["max_int_deviation"] <= 1e-6
    assert isinstance(st[0]["verify"]["scip_objective"], float) and isinstance(st[0]["verify"]["scip_stage"], int)
    # the release step errs after a verified region incumbent: still an error row, incumbent kept
    good = probe_instance()[0]
    real_verify = good.verify
    calls = {"n": 0}

    def flaky(x, tau=None, **kw):
        calls["n"] += 1
        # the region stage verifies its incumbent twice (SCIPSolver.solve, then _verify_take)
        return real_verify(x, tau=tau, **kw) if calls["n"] <= 2 else (False, {"reason": "forced_late", "objective": 0.0})
    good.verify = flaky
    tr2 = TrustRegion(I0, I1, 0, int(elig.sum()))                   # Delta 0: closed quickly, then released
    r2 = trust_region_search(good, 3.0, 0, tr=tr2, warm=None)
    st2 = r2.info["realised"]["stages"]
    if len(st2) == 2 and st2[0]["status"] in ("optimal", "feasible"):
        assert r2.status == "error" and r2.x is not None and r2.objective is not None
        assert r2.info["reason"].startswith("solver_incumbent_failed_verification:unconstrained:forced_late")
        assert st2[1]["status"] == "error" and st2[1]["verify"]["reason"] == "forced_late"
    # a clean run is unchanged
    ok = trust_region_search(inst, 2.0, 0, tr=tr, warm=None)
    assert ok.status in ("found", "none") and "reason" not in ok.info
    assert all("verify" not in s for s in ok.info["realised"]["stages"])


#: The keys of every stage record. An error stage adds ``verify`` / ``n_sols``, a rounded one
#: ``rounded`` / ``rounding``.
STAGE_KEYS = {"phase", "time_limit", "wall", "status", "scip_status", "objective", "improved",
              "warm_accepted", "warm_reason", "warm_retry", "n_nodes", "tr_distance"}
#: An incumbent slightly off integrality, beyond the verifier's atol 1e-6, that SCIP's own check accepts
#: (feastol 1e-6 on the scaled row activities).
OFF_INTEGRALITY = 1.5e-6


def _read_incumbents_through(monkeypatch, perturb):
    """Every SCIP incumbent reaches `inst.verify` as ``perturb(x)``: SCIP's stored solution itself is
    untouched (its own check still accepts it), only the vector `SCIPSolver.solve` reads back."""
    real = SCIPSolver._sol_vector
    monkeypatch.setattr(SCIPSolver, "_sol_vector", lambda self, sol: perturb(real(self, sol)))


def _probe_region(inst, delta):
    elig = binary_mask(inst)
    I0, I1 = select_by_score(np.linspace(0.0, 1.0, inst.n), elig, 2, 2)
    return TrustRegion(I0, I1, delta, int(elig.sum()))


def test_a_stage_incumbent_off_integrality_is_rounded_and_reverified(monkeypatch):
    """A stage whose SCIP incumbent fails `inst.verify` is rounded on
    its integer columns and re-verified on the original rows. The verified rounded point is the
    stage's incumbent with its objective recomputed by the instance (not SCIP's value), the stage
    carries ``rounded`` and the deviation, the row is a FOUND row, and a closed region still releases
    with the rounded point as the warm start."""
    inst, _, opt = probe_instance()
    tr = _probe_region(inst, 4)

    def nudged(x):                                   # one of SCIP's ones moved to 1 - 1.5e-6
        y = x.copy()
        y[int(np.argmax(y))] = 1.0 - OFF_INTEGRALITY
        return y
    _read_incumbents_through(monkeypatch, nudged)
    assert inst.verify(nudged(np.ones(inst.n)))[1]["reason"] == "not_integral"   # the nudge alone fails verify
    r = trust_region_search(inst, 3.0, 0, tr=tr, warm=None, release=False)
    assert r.status == "found" and r.found and "reason" not in r.info and "verify" not in r.info
    ok, vinfo = inst.verify(r.x)
    assert ok and np.array_equal(r.x, np.round(r.x))                  # the ROUNDED point, verified
    assert r.objective == vinfo["objective"] == inst.objective(r.x)   # recomputed on it by the instance
    check_arm_soundness(inst, r)
    st = r.info["realised"]["stages"]
    assert len(st) == 1 and st[0]["phase"] == "tr" and r.info["realised"]["incumbent_phase"] == "tr"
    s = st[0]
    assert set(s) == STAGE_KEYS | {"rounded", "rounding"} and "verify" not in s and "n_sols" not in s
    assert s["status"] in ("optimal", "feasible") and s["rounded"] is True and s["improved"] is True
    assert s["objective"] == r.objective and s["tr_distance"] == tr.distance(r.x)
    rd = s["rounding"]                               # the solver's facts about the UNROUNDED incumbent
    assert rd["reason"] == "not_integral" and rd["scip_check"] is True   # SCIP accepted it. Our atol did not
    assert abs(rd["max_int_deviation"] - OFF_INTEGRALITY) <= 1e-12 and rd["max_int_deviation"] > 1e-6
    assert isinstance(rd["scip_objective"], float) and rd["integral"] is False and rd["feasible"] is False
    # a closed region still releases: the rounded `tr` stage is `optimal`, the rest of the budget goes
    # to the unrestricted problem, warm-started with the rounded point (SCIP accepts it)
    r2 = trust_region_search(inst, 5.0, 0, tr=_probe_region(inst, 0), warm=None, release=True)
    st2 = r2.info["realised"]["stages"]
    assert r2.status == "found" and st2[0]["rounded"] is True and st2[0]["status"] == "optimal"
    assert len(st2) == 2 and st2[1]["phase"] == "unconstrained" and r2.info["realised"]["tr_closed"] is True
    assert st2[1]["warm_accepted"] is True and st2[1]["rounded"] is True
    assert abs(r2.objective - opt) <= 1e-9
    check_arm_soundness(inst, r2)


def test_a_stage_incumbent_infeasible_after_rounding_stays_an_error_row(monkeypatch):
    """The rule's fallback: when the rounded point fails `inst.verify` too, the stage and the row are
    an error (the keys and solver facts of an error stage, no incumbent, no flag)."""
    inst, _, _ = probe_instance()
    tr = _probe_region(inst, 4)
    # every column 1.5e-6: not integral, and the rounded point (all zeros) covers no row
    _read_incumbents_through(monkeypatch, lambda x: np.full_like(x, OFF_INTEGRALITY))
    ok, info = inst.verify(np.zeros(inst.n))
    assert not ok and info["reason"] == "rows_violated"
    r = trust_region_search(inst, 2.0, 0, tr=tr, warm=None)
    assert r.status == "error" and not r.found and r.x is None and r.objective is None and r.trace == []
    assert r.info["reason"].startswith("solver_incumbent_failed_verification:tr:not_integral:scip_check=True")
    st = r.info["realised"]["stages"]
    assert len(st) == 1 and r.info["realised"]["incumbent_phase"] is None
    s = st[0]
    assert set(s) == STAGE_KEYS | {"verify", "n_sols"} and "rounded" not in s and "rounding" not in s
    assert s["status"] == "error" and s["objective"] is None and s["improved"] is False and s["tr_distance"] is None
    assert s["verify"]["reason"] == "not_integral" and s["verify"]["scip_check"] is True and s["n_sols"] >= 1
    assert abs(s["verify"]["max_int_deviation"] - OFF_INTEGRALITY) <= 1e-12
    assert r.info["verify"] == s["verify"]


def test_a_stage_whose_incumbent_verifies_at_once_is_not_rounded():
    """No verify error, no rounding: the stage record has exactly STAGE_KEYS and no flag
    (the rule touches the error path only)."""
    inst, _, opt = probe_instance()
    tr = _probe_region(inst, 4)
    r = trust_region_search(inst, 3.0, 0, tr=tr, warm=None)
    assert r.status == "found" and "reason" not in r.info and "verify" not in r.info
    assert r.info["realised"]["stages"], "no stage ran"
    for s in r.info["realised"]["stages"]:
        assert set(s) == STAGE_KEYS, s
        assert s["status"] in ("optimal", "feasible")
    check_arm_soundness(inst, r)


def test_rounded_stage_takes_the_status_a_verified_incumbent_gets(monkeypatch):
    """`SCIPSolver.solve` maps a verified incumbent to `optimal` iff SCIP's status is `optimal`, else
    `feasible`. A rounded incumbent gets the same mapping (a `tr` stage at its time limit gives
    `feasible`: not closed, so no release), and a solver error WITHOUT a raw vector
    (`x_unverified` None, e.g. `optimal_above_cutoff`) is not rounded."""
    inst, x_opt, opt = probe_instance()
    tr = _probe_region(inst, 4)
    nudged = x_opt.copy()
    nudged[int(np.argmax(nudged))] = 1.0 - OFF_INTEGRALITY
    facts = {"reason": "not_integral", "integral": False, "feasible": False, "scip_check": True,
             "scip_objective": opt, "max_int_deviation": float(np.max(np.abs(nudged - np.round(nudged))))}
    plan = {"raw": nudged, "verify": dict(facts)}

    def fake_solve(self, time_limit, lb=None, ub=None, cutoff=None, warm=None, collect_pool=False,
                   obj_override=None):
        return SolveResult(status="error", x=None, obj=None, dual_bound=-math.inf, wall=0.01, n_nodes=3,
                           scip_status="timelimit", trace=[(0.005, opt)],
                           info={"verify": dict(plan["verify"]), "n_sols": 1}, x_unverified=plan["raw"])
    monkeypatch.setattr(TrustRegionSolver, "solve", fake_solve)
    r = trust_region_search(inst, 2.0, 0, tr=tr, warm=None, release=True)
    st = r.info["realised"]["stages"]
    assert len(st) == 1 and st[0]["status"] == "feasible" and st[0]["rounded"] is True
    assert st[0]["rounding"] == facts and st[0]["scip_status"] == "timelimit"
    assert r.info["realised"]["tr_closed"] is False and r.info["scip_status"] == "restricted:timelimit"
    assert r.status == "found" and np.array_equal(r.x, x_opt) and r.objective == inst.objective(x_opt)
    assert len(r.trace) == 1 and r.trace[0][1] == opt                 # SCIP's trace, on the arm's clock
    # no raw vector: nothing to round, the error stands with the solver's facts
    plan["raw"], plan["verify"] = None, {"reason": "optimal_above_cutoff", "objective": opt}
    r0 = trust_region_search(inst, 2.0, 0, tr=tr, warm=None, release=True)
    s0 = r0.info["realised"]["stages"][0]
    assert r0.status == "error" and r0.x is None and s0["status"] == "error" and "rounded" not in s0
    assert s0["verify"] == {"reason": "optimal_above_cutoff", "objective": opt}
    assert r0.info["reason"] == "solver_incumbent_failed_verification:tr:optimal_above_cutoff:scip_check=None"


def test_tr_clipped_compares_with_the_requested_counts():
    """A count larger than the number of binaries is a clip, even with nothing else."""
    p = TrustRegionParams(k0=400, k1=0, delta=1)
    assert p.raw_counts(80) == (400, 0) and p.counts(80) == (80, 0) and p.counts(80, clip=False) == (80, 0)
    assert TrustRegionParams(units="frac", k0=0.5, k1=0.07, delta=0.1).raw_counts(100) == (50, 7)
    inst, _, _ = probe_instance()
    el = binary_mask(inst)
    p1 = np.linspace(0.0, 1.0, inst.n)
    I0, I1 = select_by_score(p1, el, *p.counts(80))
    tr = TrustRegion(I0, I1, 1, 80)
    f = region_fields(p, tr, inst, p.raw_counts(80))
    assert f["tr_k0"] == 80 and f["tr_k0_req"] == 400 and f["tr_clipped"] is True
    q = TrustRegionParams(k0=40, k1=5, delta=1)
    I0, I1 = select_by_score(p1, el, *q.counts(80))
    assert region_fields(q, TrustRegion(I0, I1, 1, 80), inst, q.raw_counts(80))["tr_clipped"] is False


# --------------------------------------------------------------------------- 9. time accounting
def test_time_accounting_uses_the_budget_and_respects_a_tight_one(one_thread):
    from cgmde.eval.run import _chain_trust_region
    inst = ES.sample("setcover", 7, "default", n_rows=250, n_cols=500, density=0.05)
    model, cfg = tiny_model(hidden=16)
    ctx = context(inst, model, cfg)
    B = 3.0
    c3 = _chain_trust_region("chain_trust_region", inst, B, 0,
                             params=TrustRegionParams(units="frac", k0=0.5, k1=0.0, delta=0.05), **ctx)
    for r in (c3,):
        rr = r.info["realised"]
        last = rr["stages"][-1]
        proved = r.info["scip_status"] == "optimal" and last["phase"] != "tr"
        assert r.wall >= 0.9 * B or proved, (r.arm, r.wall, rr["stages"])
        assert r.solver_seconds <= B + 1.0
        assert sum(s["wall"] for s in rr["stages"]) == pytest.approx(r.solver_seconds)
        check_arm_soundness(inst, r)
    cr = c3.info["realised"]
    assert cr["chain_seconds"] + sum(s["wall"] for s in cr["stages"]) <= c3.wall + 1e-3
    assert cr["chain_seconds"] <= 0.5 * B + 0.5                          # the cap (plus one cut chain)
    assert cr["tr_overrun_s"] == pytest.approx(c3.wall - B)
