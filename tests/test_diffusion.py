import numpy as np
import pytest

from cgmde.diffusion import (Schedule, coherent_path_uniforms, expected_level_weight,
                            expected_total_weight, level_grid, loss_weight, mask_at_level,
                            mask_tokens, reveal_count, sample_levels, token_loss_weights,
                            unweighted_weight)

KINDS = ("linear", "cosine")


# ---------------------------------------------------------------------------
# endpoints, path coherence, marginal frequencies
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("K", [1, 7, 64])
def test_alpha_endpoints_and_monotone(kind, K):
    s = Schedule(K, kind)
    assert s.alpha(0) == 1.0 and s.alpha(K) == 0.0          # exact
    a = s.alpha(np.arange(K + 1))
    assert a.shape == (K + 1,) and a[0] == 1.0 and a[-1] == 0.0
    assert np.all(np.diff(a) < 0)
    assert np.allclose(s.mask_prob(np.arange(K + 1)), 1.0 - a)


def test_linear_alpha_closed_form():
    s = Schedule(64)
    k = np.arange(65)
    assert np.allclose(s.alpha(k), 1.0 - k / 64, atol=1e-15)
    assert isinstance(s.alpha(3), float)


@pytest.mark.parametrize("kind", KINDS)
def test_coherent_path_never_unmasks(kind):
    K, n = 16, 500
    s = Schedule(K, kind)
    U = coherent_path_uniforms(np.random.default_rng(0), n)
    assert U.shape == (n,) and np.all(U > 0.0) and np.all(U <= 1.0)
    prev = mask_at_level(U, 0, s)
    assert not prev.any()                                    # clean at k = 0
    for k in range(1, K + 1):
        cur = mask_at_level(U, k, s)
        assert cur.dtype == bool and cur.shape == (n,)
        assert np.all(cur >= prev), f"unmasking between {k - 1} and {k}"
        prev = cur
    assert prev.all()                                        # all-mask at k = K


def test_all_mask_at_K_even_with_zero_uniform():
    # a caller-supplied U containing an exact 0 must still be fully masked at K
    U = np.array([0.0, 0.3, 1.0])
    assert mask_at_level(U, 4, Schedule(4)).all()
    assert not mask_at_level(U, 0, Schedule(4)).any()


@pytest.mark.parametrize("kind", KINDS)
def test_marginal_mask_frequency(kind):
    K, n = 16, 20000
    s = Schedule(K, kind)
    rng = np.random.default_rng(1)
    for k in (1, 4, 8, 13, 15):
        p = 1.0 - s.alpha(k)
        coherent = mask_at_level(coherent_path_uniforms(rng, n), k, s).mean()
        fresh = mask_tokens(rng, n, k, s).mean()
        assert abs(coherent - p) < 0.01, (k, coherent, p)
        assert abs(fresh - p) < 0.01, (k, fresh, p)


def test_mask_tokens_paths_and_determinism():
    s = Schedule(8)
    rng_a, rng_b = np.random.default_rng(3), np.random.default_rng(3)
    assert np.array_equal(mask_tokens(rng_a, 100, 5, s), mask_tokens(rng_b, 100, 5, s))
    U = coherent_path_uniforms(np.random.default_rng(4), 50)
    assert np.array_equal(mask_tokens(None, 50, 3, s, U=U), mask_at_level(U, 3, s))
    assert np.array_equal(mask_tokens(None, 50, 3, 8, U=U), mask_at_level(U, 3, s))  # int K accepted
    assert mask_tokens(np.random.default_rng(0), 0, 3, s).shape == (0,)
    assert mask_tokens(np.random.default_rng(0), 10, 8, s).all()
    assert not mask_tokens(np.random.default_rng(0), 10, 0, s).any()
    with pytest.raises(ValueError):
        mask_tokens(None, 50, 3, s)                          # no rng and no U
    with pytest.raises(ValueError):
        mask_tokens(None, 49, 3, s, U=U)                     # shape mismatch


# ---------------------------------------------------------------------------
# reveal coefficients
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("K", [7, 64, 100])
def test_r_step_and_hazard_linear_exact(K):
    s = Schedule(K)
    for k in range(1, K + 1):
        assert abs(s.r_step(k) - 1.0 / k) < 1e-12
        assert abs(s.hazard(k) - 1.0 / (K - k + 1)) < 1e-12
    ks = np.arange(1, K + 1)
    assert np.max(np.abs(s.r_step(ks) - 1.0 / ks)) < 1e-12
    assert s.hazard(K) == 1.0


@pytest.mark.parametrize("K", [7, 64, 100])
def test_r_closed_form_linear(K):
    s = Schedule(K)
    for k in range(1, K + 1):
        for l in range(k):
            assert abs(s.r(k, l) - (k - l) / k) < 1e-12
        assert s.r(k, 0) == 1.0                               # last step reveals everything
    kk, ll = np.meshgrid(np.arange(1, K + 1), np.arange(K), indexing="ij")
    ok = ll < kk
    assert np.max(np.abs(s.r(kk[ok], ll[ok]) - (kk[ok] - ll[ok]) / kk[ok])) < 1e-12


@pytest.mark.parametrize("kind", KINDS)
def test_skipped_step_composition(kind):
    # revealing k -> m then m -> l has the same overall reveal probability as k -> l
    K = 24
    s = Schedule(K, kind)
    for k in range(2, K + 1):
        for m in range(1, k):
            for l in range(m):
                lhs = s.r(k, l)
                rhs = s.r(k, m) + (1.0 - s.r(k, m)) * s.r(m, l)
                assert abs(lhs - rhs) < 1e-12, (k, m, l)
    assert s.r(K, 0) == 1.0
    a = s.alpha(np.arange(K + 1))
    hz = s.hazard(np.arange(1, K + 1))
    assert np.allclose(1.0 - hz, a[1:] / a[:-1])


def test_r_validation():
    s = Schedule(8)
    with pytest.raises(ValueError):
        s.r(3, 3)
    with pytest.raises(ValueError):
        s.r(3, 5)
    with pytest.raises(ValueError):
        s.r(0, 0)
    with pytest.raises(ValueError):
        s.r(9, 0)
    with pytest.raises(ValueError):
        s.alpha(-1)
    with pytest.raises(ValueError):
        s.hazard(0)
    with pytest.raises(TypeError):
        s.alpha(2.0)
    with pytest.raises(ValueError):
        Schedule(0)
    with pytest.raises(ValueError):
        Schedule(8, "sigmoid")


# ---------------------------------------------------------------------------
# loss weights
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("K", [1, 5, 64, 128])
def test_expected_total_weight_is_one(kind, K):
    s = Schedule(K, kind)
    for n in (1, 3, 1000):
        assert abs(expected_total_weight(s, n) - 1.0) < 1e-9
    assert abs(expected_total_weight(K, 10) - 1.0) < 1e-9                # int K accepted


def test_expected_level_weight_constant_in_k_for_linear():
    s = Schedule(64)
    ks = np.arange(1, 65)
    assert np.max(np.abs(expected_level_weight(ks, s) - 1.0)) < 1e-9
    assert abs(expected_level_weight(1, s) - 1.0) < 1e-12
    c = Schedule(64, "cosine")                    # not constant, but still sums to 1
    lw = expected_level_weight(ks, c)
    assert not np.allclose(lw, 1.0) and abs(lw.mean() - 1.0) < 1e-9


def test_loss_weight_linear_closed_form():
    K, n = 64, 37
    s = Schedule(K)
    for k in range(1, K + 1):
        t = k / K
        assert abs(loss_weight(k, s, n) - 1.0 / (t * n)) < 1e-12
        assert loss_weight(k, s, n) == loss_weight(k, K, n)
    assert np.allclose(loss_weight(np.arange(1, K + 1), s, n), K / (np.arange(1, K + 1) * n))
    with pytest.raises(ValueError):
        loss_weight(3, s, 0)
    with pytest.raises(ValueError):
        loss_weight(0, s, 5)


def test_token_loss_weights_variants():
    s = Schedule(16)
    mask = np.array([True, False, True, True, False])
    k, n, m = 4, mask.size, 3
    w_nelbo = token_loss_weights(mask, k, s, "nelbo")
    assert w_nelbo.shape == mask.shape and np.all(w_nelbo[~mask] == 0.0)
    assert np.allclose(w_nelbo[mask], 16 * (1.0 / k) / n)
    w_unw = token_loss_weights(mask, k, s, "unweighted")
    assert np.allclose(w_unw[mask], 1.0 / m) and abs(w_unw.sum() - 1.0) < 1e-12
    assert unweighted_weight(mask) == 1.0 / m and unweighted_weight(np.zeros(5, bool)) == 1.0
    w_hyb = token_loss_weights(mask, k, s, "hybrid", hybrid_lambda=0.01)
    assert np.allclose(w_hyb, w_nelbo + 0.01 * w_unw)
    # empty mask contributes zero under every weighting and is never divided by |M|
    for wt in ("nelbo", "unweighted", "hybrid"):
        assert not token_loss_weights(np.zeros(5, bool), k, s, wt).any()
        assert token_loss_weights(np.zeros(0, bool), k, s, wt).shape == (0,)
    with pytest.raises(ValueError):
        token_loss_weights(mask, k, s, "maskgit")
    with pytest.raises(ValueError):
        token_loss_weights(mask, 0, s)


# ---------------------------------------------------------------------------
# level sampling
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("K", [1, 5, 64])
def test_stratified_levels_permutation_when_B_equals_K(K):
    for seed in range(5):
        k = sample_levels(np.random.default_rng(seed), K, K)
        assert k.dtype == np.int64 and k.shape == (K,)
        assert sorted(k.tolist()) == list(range(1, K + 1))


def test_stratified_levels_coverage_and_range():
    K = 16
    k = sample_levels(np.random.default_rng(7), 3 * K, K)               # every level 3 times
    assert np.array_equal(np.bincount(k, minlength=K + 1)[1:], np.full(K, 3))
    k = sample_levels(np.random.default_rng(7), 5, K)                   # B < K: in range, distinct
    assert k.min() >= 1 and k.max() <= K and len(set(k.tolist())) == 5
    k = sample_levels(np.random.default_rng(7), 37, K)                  # B not a multiple of K
    counts = np.bincount(k, minlength=K + 1)[1:]
    assert k.min() >= 1 and k.max() <= K and set(counts.tolist()) <= {2, 3}
    assert sample_levels(np.random.default_rng(0), 0, K).shape == (0,)
    # stratified marginal is uniform across batches
    hist = np.zeros(K + 1)
    for seed in range(200):
        hist += np.bincount(sample_levels(np.random.default_rng(seed), 8, K), minlength=K + 1)
    assert hist[0] == 0 and np.max(np.abs(hist[1:] / hist.sum() - 1.0 / K)) < 0.02


def test_stratified_levels_are_permuted_and_deterministic():
    K = 32
    a = sample_levels(np.random.default_rng(11), K, K)
    b = sample_levels(np.random.default_rng(11), K, K)
    assert np.array_equal(a, b)
    assert not np.array_equal(a, np.arange(1, K + 1))               # a random order
    assert not np.array_equal(sample_levels(np.random.default_rng(12), K, K), a)


def test_non_stratified_levels():
    K = 10
    k = sample_levels(np.random.default_rng(2), 5000, K, stratified=False)
    assert k.min() >= 1 and k.max() <= K
    freq = np.bincount(k, minlength=K + 1)[1:] / k.size
    assert np.max(np.abs(freq - 1.0 / K)) < 0.02
    with pytest.raises(ValueError):
        sample_levels(np.random.default_rng(0), 4, 0)


# ---------------------------------------------------------------------------
# reveal counts (inference)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("kind", KINDS)
def test_reveal_count_fixed_monotone_and_capped(kind):
    K = 32
    s = Schedule(K, kind)
    for n in (0, 1, 2, 5, 100):
        for k in (1, 7, 32):
            prev = 0
            for l in range(k, -1, -1):                       # r(k, l) increases as l decreases
                c = reveal_count(None, n, k, l, s, "fixed")
                assert isinstance(c, int) and 0 <= c <= n
                assert c >= prev, (n, k, l)
                if n > 0 and l < k:
                    assert c >= 1
                if l == k:
                    assert c == 0
                if l == 0:
                    assert c == n
                prev = c
    assert reveal_count(None, 100, 10, 5, s, "fixed") == int(np.floor(s.r(10, 5) * 100 + 0.5))
    if kind == "linear":                                     # an int K means the linear schedule
        assert reveal_count(None, 100, 10, 5, K, "fixed") == reveal_count(None, 100, 10, 5, s, "fixed")


def test_reveal_count_binomial():
    K = 32
    s = Schedule(K)
    rng = np.random.default_rng(5)
    for n in (0, 1, 50):
        for k in (1, 8, 32):
            for l in range(k + 1):
                c = reveal_count(rng, n, k, l, s, "binomial")
                assert isinstance(c, int) and 0 <= c <= n
                if l == 0:
                    assert c == n
                if l == k or n == 0:
                    assert c == 0
    draws = np.array([reveal_count(rng, 40, 8, 4, s, "binomial") for _ in range(4000)])
    assert abs(draws.mean() - 40 * s.r(8, 4)) < 0.5             # mean 20, sd of the mean 0.05
    a = reveal_count(np.random.default_rng(9), 40, 8, 4, s)
    assert a == reveal_count(np.random.default_rng(9), 40, 8, 4, s)
    with pytest.raises(ValueError):
        reveal_count(None, 40, 8, 4, s, "binomial")
    with pytest.raises(ValueError):
        reveal_count(rng, 40, 4, 8, s)
    with pytest.raises(ValueError):
        reveal_count(rng, 40, 8, 4, s, "greedy")
    with pytest.raises(ValueError):
        reveal_count(rng, -1, 8, 4, s)


# ---------------------------------------------------------------------------
# inference level grids
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("allocation", ("linear", "cosine"))
@pytest.mark.parametrize("K,S", [(64, 32), (64, 64), (64, 1), (10, 4), (100, 7), (3, 2)])
def test_level_grid_endpoints_and_strictly_decreasing(allocation, K, S):
    g = level_grid(S, K, allocation)
    assert g.dtype == np.int64 and g.shape == (S + 1,)
    assert g[0] == K and g[-1] == 0
    assert np.all(np.diff(g) < 0)
    if S == K:
        assert np.array_equal(g, np.arange(K, -1, -1))


def test_level_grid_linear_is_equally_spaced():
    assert np.array_equal(level_grid(32, 64, "linear"), np.arange(64, -1, -2))
    assert np.array_equal(level_grid(4, 10, "linear"), [10, 8, 5, 2, 0])


def test_cosine_grid_reveals_fewer_tokens_early_and_more_late():
    K, S = 64, 32
    s = Schedule(K)
    lin, cos = level_grid(S, K, "linear"), level_grid(S, K, "cosine")
    assert cos[1] > lin[1]                                     # fewer tokens revealed in level 1
    assert s.r(K, cos[1]) < s.r(K, lin[1])
    n = 640
    assert reveal_count(None, n, K, cos[1], s, "fixed") < reveal_count(None, n, K, lin[1], s, "fixed")
    # ... and more in the final step
    assert cos[-2] > lin[-2]
    # cosine follows round(K cos(pi/2 s/S)). The strictness fix-up only lowers the
    # early levels where consecutive targets differ by less than one, and is a no-op
    # in the second half of the grid where the targets drop by more than one per step
    target = np.rint(K * np.cos(0.5 * np.pi * np.arange(S + 1) / S)).astype(np.int64)
    assert np.all(cos <= target)
    assert np.array_equal(cos[S // 2:], target[S // 2:])
    assert np.array_equal(cos[:4], [64, 63, 62, 61])            # collisions resolved one level apart


def test_level_grid_validation():
    with pytest.raises(ValueError):
        level_grid(65, 64)
    with pytest.raises(ValueError):
        level_grid(0, 64)
    with pytest.raises(ValueError):
        level_grid(4, 64, "sqrt")
    with pytest.raises(ValueError):
        level_grid(1, 0)


def test_full_mask_level_law_returns_K_and_consumes_no_randomness():
    """`law="full_mask"` trains only on the fully masked state."""
    from cgmde.diffusion import sample_levels
    rng = np.random.default_rng(7)
    before = rng.bit_generator.state
    k = sample_levels(rng, 5, 64, True, law="full_mask")
    assert k.dtype == np.int64 and k.tolist() == [64] * 5
    assert rng.bit_generator.state == before                      # the rng is untouched
    assert sample_levels(rng, 0, 64, True, law="full_mask").shape == (0,)
    assert sample_levels(np.random.default_rng(7), 6, 64, True, law="uniform").tolist() == \
        sample_levels(np.random.default_rng(7), 6, 64, True).tolist()    # the default law is unchanged
    with pytest.raises(ValueError):
        sample_levels(rng, 3, 64, True, law="bogus")
