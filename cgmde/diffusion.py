"""Absorbing-mask diffusion: schedule, coherent forward masking, reveal
coefficients and loss weights.

Everything here is pure numpy and deterministic given an explicit
``numpy.random.Generator``. Nothing reads global RNG state or environment
variables.

Conventions
-----------
* Levels are integers ``k = 0..K``.  ``k = 0`` is the clean assignment, ``k = K`` the
  all-mask state.  ``alpha_k`` is the survival (visible) probability of a token at
  level ``k``: ``alpha_0 = 1``, ``alpha_K = 0`` (both exact), strictly decreasing.
* ``kind='linear'``: ``alpha_k = 1 - k/K``.  This is THE training
  schedule.  The training objective is schedule invariant, so the
  linear grid is also the coordinate system in which inference level grids are
  expressed (``k/K`` = mask fraction).
* ``kind='cosine'``: ``alpha_k = cos(pi/2 * k/K)``.  INFERENCE-ONLY allocation
  option. Also used in tests to check that the identities below do
  not depend on the linear form.
* Coherent forward path: one uniform ``U_i`` per token, reused along
  the whole path. Token ``i`` is MASK at level ``k`` iff ``U_i > alpha_k``.  Masks are
  therefore nested in forward time (never unmasked) and the marginal mask
  probability at level ``k`` is exactly ``1 - alpha_k``.  Training may instead draw
  fresh independent masks with the same marginal.
* Reveal coefficient ``r(k, l) = (alpha_l - alpha_k) / (1 - alpha_k)``
  for ``0 <= l < k <= K``: the probability that a token masked at level ``k`` is
  visible at level ``l`` (skipped steps included).  ``r_step(k) = r(k, k-1)``, which
  is ``1/k`` on the linear grid.  Composition identity for every schedule:
  ``r(k, l) = r(k, m) + (1 - r(k, m)) r(m, l)``.
* Loss weight ``K * r_step(k) / n_tok`` per masked token with
  ``k ~ Unif{1..K}`` gives an unbiased estimator of the discrete-time NELBO.  The
  expected total weight per example is exactly 1 for any schedule (telescoping
  sum) and on the linear grid every level contributes 1 in expectation.  Examples
  with an empty mask contribute 0 and are never divided by ``|M_k|``.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from numpy.typing import ArrayLike

SCHEDULE_KINDS = ("linear", "cosine")
REVEAL_POLICIES = ("binomial", "fixed")
ALLOCATIONS = ("linear", "cosine")
LOSS_WEIGHTINGS = ("nelbo", "unweighted", "hybrid")


# ----------------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------------
def _levels(k: ArrayLike, lo: int, hi: int, name: str = "k") -> np.ndarray:
    """Validate integer level(s) in ``[lo, hi]`` and return them as an int64 array."""
    arr = np.asarray(k)
    if arr.dtype.kind not in "iu":
        raise TypeError(f"{name} must be integer-valued, got dtype {arr.dtype}")
    if arr.size and (arr.min() < lo or arr.max() > hi):
        raise ValueError(f"{name} must lie in [{lo}, {hi}], got range "
                         f"[{arr.min()}, {arr.max()}]")
    return arr.astype(np.int64, copy=False)


def _scalar_or_array(x: np.ndarray) -> float | np.ndarray:
    """Return a Python float for 0-d input, otherwise the array itself."""
    return float(x) if np.ndim(x) == 0 else x


def _as_schedule(schedule: "Schedule | int") -> "Schedule":
    """Accept a ``Schedule`` or an integer ``K`` (meaning the linear schedule)."""
    if isinstance(schedule, Schedule):
        return schedule
    if isinstance(schedule, (int, np.integer)) and not isinstance(schedule, bool):
        return Schedule(int(schedule))
    raise TypeError(f"expected Schedule or int K, got {type(schedule).__name__}")


# ----------------------------------------------------------------------------
# schedule
# ----------------------------------------------------------------------------
@dataclass(frozen=True)
class Schedule:
    """Survival-probability schedule ``alpha_k`` on the grid ``k = 0..K``.

    Guarantees: ``alpha(0) == 1.0`` and ``alpha(K) == 0.0`` exactly for both kinds, and
    ``alpha`` is strictly decreasing in ``k`` (checked at construction, so ``r`` and
    ``hazard`` never divide by zero). All methods accept a Python int or an integer
    array of levels and return a float or a float64 array accordingly.
    """

    K: int
    kind: str = "linear"
    _alphas: np.ndarray = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        if isinstance(self.K, bool) or not isinstance(self.K, (int, np.integer)) or self.K < 1:
            raise ValueError(f"K must be a positive integer, got {self.K!r}")
        if self.kind not in SCHEDULE_KINDS:
            raise ValueError(f"kind must be one of {SCHEDULE_KINDS}, got {self.kind!r}")
        object.__setattr__(self, "K", int(self.K))
        k = np.arange(self.K + 1, dtype=np.float64)
        if self.kind == "linear":
            a = 1.0 - k / self.K
        else:
            a = np.cos(0.5 * np.pi * k / self.K)
        a[0] = 1.0     # exact endpoints (cos(pi/2) is 6e-17 in floating point)
        a[-1] = 0.0
        if np.any(np.diff(a) >= 0.0):
            raise ValueError(f"alpha is not strictly decreasing for kind={self.kind!r}, K={self.K}"
                             " (K too large for the floating-point cosine)")
        object.__setattr__(self, "_alphas", a)

    # -- survival / masking probabilities -------------------------------------
    def alpha(self, k: ArrayLike) -> float | np.ndarray:
        """Survival probability ``alpha_k`` for ``0 <= k <= K``."""
        return _scalar_or_array(self._alphas[_levels(k, 0, self.K)])

    def mask_prob(self, k: ArrayLike) -> float | np.ndarray:
        """Marginal masking probability ``1 - alpha_k`` for ``0 <= k <= K``."""
        return _scalar_or_array(1.0 - self._alphas[_levels(k, 0, self.K)])

    def hazard(self, k: ArrayLike) -> float | np.ndarray:
        """Masking probability of a visible token in the forward step ``k-1 -> k``,
        ``1 - alpha_k / alpha_{k-1}`` for ``1 <= k <= K`` (``hazard(K) == 1``)."""
        kk = _levels(k, 1, self.K)
        return _scalar_or_array(1.0 - self._alphas[kk] / self._alphas[kk - 1])

    # -- reveal coefficients ----------------------------------------------------
    def r(self, k: ArrayLike, l: ArrayLike) -> float | np.ndarray:
        """Reveal probability ``(alpha_l - alpha_k) / (1 - alpha_k)`` of a token masked
        at level ``k`` when jumping to level ``l``, for ``0 <= l < k <= K``.

        ``r(k, 0) == 1.0`` exactly (everything is revealed at the last step).
        """
        kk = _levels(k, 1, self.K, "k")
        ll = _levels(l, 0, self.K - 1, "l")
        kk, ll = np.broadcast_arrays(kk, ll)
        if kk.size and np.any(ll >= kk):
            raise ValueError("r(k, l) requires l < k elementwise")
        ak = self._alphas[kk]
        return _scalar_or_array((self._alphas[ll] - ak) / (1.0 - ak))

    def r_step(self, k: ArrayLike) -> float | np.ndarray:
        """Single-step reveal probability ``r(k, k-1)`` for ``1 <= k <= K``
        (equals ``1/k`` on the linear schedule)."""
        kk = _levels(k, 1, self.K)
        return self.r(kk, kk - 1)


# ----------------------------------------------------------------------------
# level sampling (training)
# ----------------------------------------------------------------------------
def sample_levels(rng: np.random.Generator, batch_size: int, K: int,
                  stratified: bool = True, law: str = "uniform") -> np.ndarray:
    """Draw ``batch_size`` training levels in ``{1, ..., K}`` (int64 array).

    ``law="full_mask"`` (``DiffusionConfig.level_law``) returns ``K`` for every
    state (the one-step-predictor objective: every training state is the fully masked one) and
    consumes no random numbers. ``law="uniform"`` is the absorbing-diffusion objective below.

    ``stratified=True``: one ``u ~ Unif(0, 1)`` per batch and
    ``k_b = ceil(K * ((b + u) / B mod 1))`` for ``b = 0..B-1``, then a random
    permutation.  The formula is evaluated in exact integer arithmetic (``u`` enters
    only through ``ceil(K u) in {1..K}``), so the guarantees are bit-exact: every
    level lies in ``[1, K]``, for ``B == K`` the result is a permutation of ``1..K``,
    for ``B = mK`` every level appears exactly ``m`` times, and the marginal law of each
    ``k_b`` is uniform on ``{1..K}``.  ``stratified=False`` draws iid uniform levels.
    """
    K = int(K)
    B = int(batch_size)
    if K < 1:
        raise ValueError(f"K must be >= 1, got {K}")
    if B < 0:
        raise ValueError(f"batch_size must be >= 0, got {B}")
    if law not in ("uniform", "full_mask"):
        raise ValueError(f"law must be 'uniform' or 'full_mask', got {law!r}")
    if B == 0:
        return np.zeros(0, dtype=np.int64)
    if law == "full_mask":
        return np.full(B, K, dtype=np.int64)
    if not stratified:
        return rng.integers(1, K + 1, size=B, dtype=np.int64)
    u = rng.random()
    while u == 0.0:                       # u must lie in the open interval (0, 1)
        u = rng.random()
    cu = min(max(int(np.ceil(K * u)), 1), K)          # ceil(K u) in {1..K}
    b = np.arange(B, dtype=np.int64)
    q, rem = np.divmod(K * b, B)
    # ceil(K (b + u) / B) = q + ceil((rem + K u) / B) = q + ceil((rem + ceil(K u)) / B)
    k = q + (-((rem + cu) // -B))
    return rng.permutation(k)


# ----------------------------------------------------------------------------
# forward masking
# ----------------------------------------------------------------------------
def coherent_path_uniforms(rng: np.random.Generator, n_tok: int) -> np.ndarray:
    """Draw the per-token uniforms ``U_i`` of one coherent forward path.

    Returns float64 values in the half-open interval ``(0, 1]`` (``1 - rng.random()``)
    so that ``U_i > alpha_K = 0`` always holds: the all-mask state at ``K`` is exact,
    the clean state at ``0`` is exact (``U_i <= 1 = alpha_0``), and
    ``P(U_i > alpha_k) = 1 - alpha_k`` exactly.
    """
    n = int(n_tok)
    if n < 0:
        raise ValueError(f"n_tok must be >= 0, got {n}")
    return 1.0 - rng.random(n)


def mask_at_level(U: ArrayLike, k: int, schedule: Schedule | int) -> np.ndarray:
    """Mask of the coherent path at level ``k``: ``True`` (MASK) iff ``U_i > alpha_k``.

    Guarantees: for a fixed ``U`` the masks are nested in forward time
    (``mask_at_level(U, k+1) >= mask_at_level(U, k)`` elementwise). Level ``0`` is
    all-clean for ``U <= 1`` and level ``K`` is all-mask (returned explicitly, so a
    ``U_i == 0`` from a caller-supplied uniform cannot survive).  ``U`` must lie in
    ``[0, 1]``.
    """
    sched = _as_schedule(schedule)
    kk = int(_levels(k, 0, sched.K))
    U = np.asarray(U, dtype=np.float64)
    if U.size and (U.min() < 0.0 or U.max() > 1.0):
        raise ValueError("U must lie in [0, 1]")
    if kk == sched.K:
        return np.ones(U.shape, dtype=bool)
    return U > sched._alphas[kk]


def mask_tokens(rng: np.random.Generator | None, n_tok: int, k: int,
                schedule: Schedule | int, U: ArrayLike | None = None) -> np.ndarray:
    """Bool mask (``True`` = MASK) of ``n_tok`` tokens at level ``k``.

    With ``U=None`` fresh independent uniforms are drawn, i.e. each token is masked
    independently with probability exactly ``1 - alpha_k`` (the training convention).
    With ``U`` given (shape ``(n_tok,)``, values in ``[0, 1]``) the mask is the
    coherent-path mask ``mask_at_level(U, k, schedule)`` and ``rng`` is unused.
    Either way the marginal law is ``q(Z_i^k | z_i^0)`` of the forward process.
    """
    sched = _as_schedule(schedule)
    n = int(n_tok)
    if n < 0:
        raise ValueError(f"n_tok must be >= 0, got {n}")
    if U is None:
        if rng is None:
            raise ValueError("mask_tokens needs an rng when U is not given")
        U = coherent_path_uniforms(rng, n)
    else:
        U = np.asarray(U, dtype=np.float64)
        if U.shape != (n,):
            raise ValueError(f"U must have shape ({n},), got {U.shape}")
    return mask_at_level(U, k, sched)


# ----------------------------------------------------------------------------
# loss weights
# ----------------------------------------------------------------------------
def loss_weight(k: ArrayLike, schedule: Schedule | int, n_tok: int) -> float | np.ndarray:
    """NELBO weight per masked token at level ``k``: ``K * r_step(k) / n_tok``.

    With ``k ~ Unif{1..K}`` and the sum over masked tokens this is an unbiased
    estimator of ``L_diff``.  On the linear grid it equals ``1 / (t * n_tok)`` with
    ``t = k / K`` (the discretised MDLM weight ``1/t``).  Requires ``n_tok >= 1``.
    """
    sched = _as_schedule(schedule)
    n = int(n_tok)
    if n < 1:
        raise ValueError(f"n_tok must be >= 1, got {n}")
    return _scalar_or_array(np.asarray(sched.r_step(k)) * (sched.K / n))


def unweighted_weight(mask: ArrayLike) -> float:
    """Per-masked-token weight of the unweighted masked-CE ablation, ``1 / max(1, |M|)``.

    ``|M|`` is the number of ``True`` entries of ``mask``. An empty mask gives 1.0,
    which multiplies zero terms (empty examples contribute 0).
    """
    m = int(np.count_nonzero(np.asarray(mask, dtype=bool)))
    return 1.0 / max(1, m)


def token_loss_weights(mask: ArrayLike, k: int, schedule: Schedule | int,
                       weighting: str = "nelbo", hybrid_lambda: float = 0.01) -> np.ndarray:
    """Per-token loss weights (float64, shape ``mask.shape``), zero on visible tokens.

    ``weighting`` follows ``DiffusionConfig.loss_weighting``:
    ``'nelbo'`` gives ``loss_weight(k, schedule, n_tok)`` on masked tokens with
    ``n_tok = mask.size``. ``'unweighted'`` gives ``1 / max(1, |M|)`` (the
    MaskGIT/BERT weighting). ``'hybrid'`` gives ``nelbo + hybrid_lambda * unweighted``
    (the D3PM-style hybrid).  An empty mask
    returns all zeros for every weighting.  ``k`` must lie in ``1..K``.
    """
    if weighting not in LOSS_WEIGHTINGS:
        raise ValueError(f"weighting must be one of {LOSS_WEIGHTINGS}, got {weighting!r}")
    if hybrid_lambda < 0.0:
        raise ValueError(f"hybrid_lambda must be >= 0, got {hybrid_lambda}")
    m = np.asarray(mask, dtype=bool)
    sched = _as_schedule(schedule)
    out = np.zeros(m.shape, dtype=np.float64)
    if m.size == 0 or not m.any():
        _levels(k, 1, sched.K)          # still validate the level
        return out
    w = 0.0
    if weighting in ("nelbo", "hybrid"):
        w += float(loss_weight(k, sched, m.size))
    if weighting == "unweighted":
        w += unweighted_weight(m)
    elif weighting == "hybrid":
        w += hybrid_lambda * unweighted_weight(m)
    out[m] = w
    return out


def expected_level_weight(k: ArrayLike, schedule: Schedule | int) -> float | np.ndarray:
    """``E|M_k| * loss_weight(k) = K (1 - alpha_k) r_step(k) = K (alpha_{k-1} - alpha_k)``.

    Independent of ``n_tok``.  On the linear grid this is exactly 1 for every ``k``
    (the level contributions are equalised in expectation).
    """
    sched = _as_schedule(schedule)
    kk = _levels(k, 1, sched.K)
    return _scalar_or_array(sched.K * (1.0 - sched._alphas[kk]) * np.asarray(sched.r_step(kk)))


def expected_total_weight(schedule: Schedule | int, n_tok: int) -> float:
    """``sum_k P(k) * E|M_k| * loss_weight(k)`` for ``k ~ Unif{1..K}`` and ``n_tok`` tokens.

    Sanity helper: the value telescopes to ``alpha_0 - alpha_K = 1`` for every
    schedule with exact endpoints, so the per-example NELBO weight is 1 in
    expectation.  Computed literally from ``mask_prob`` and ``loss_weight``.
    """
    sched = _as_schedule(schedule)
    n = int(n_tok)
    if n < 1:
        raise ValueError(f"n_tok must be >= 1, got {n}")
    ks = np.arange(1, sched.K + 1)
    p_k = 1.0 / sched.K
    expected_masked = n * np.asarray(sched.mask_prob(ks))
    return float(np.sum(p_k * expected_masked * np.asarray(loss_weight(ks, sched, n))))


# ----------------------------------------------------------------------------
# reverse-process helpers (inference)
# ----------------------------------------------------------------------------
def reveal_count(rng: np.random.Generator | None, n_masked: int, k: int, l: int,
                 schedule: Schedule | int, policy: str = "binomial") -> int:
    """Number of currently masked tokens to reveal when jumping from level ``k`` to
    level ``l <= k`` with ``n_masked`` tokens masked.

    ``'binomial'`` is the model's own kernel: ``Binomial(n_masked, r(k, l))``.
    ``'fixed'`` is the MaskGIT/LLaDA convention: ``round(r(k, l) * n_masked)`` (half up), at least 1 when ``n_masked > 0`` and
    ``l < k``. ``rng`` may be ``None`` for this policy.  Guarantees for both:
    the result lies in ``[0, n_masked]``. It is 0 when ``n_masked == 0`` or ``l == k``.
    It is exactly ``n_masked`` when ``l == 0`` (the last step reveals everything).
    ``'fixed'`` is monotone non-decreasing in ``r(k, l)``.
    """
    if policy not in REVEAL_POLICIES:
        raise ValueError(f"policy must be one of {REVEAL_POLICIES}, got {policy!r}")
    sched = _as_schedule(schedule)
    n = int(n_masked)
    if n < 0:
        raise ValueError(f"n_masked must be >= 0, got {n}")
    kk = int(_levels(k, 0, sched.K, "k"))
    ll = int(_levels(l, 0, sched.K, "l"))
    if ll > kk:
        raise ValueError(f"reveal_count requires l <= k, got l={ll} > k={kk}")
    if n == 0 or ll == kk:
        return 0
    if ll == 0:
        return n
    p = float(sched.r(kk, ll))
    if policy == "binomial":
        if rng is None:
            raise ValueError("policy 'binomial' needs an rng")
        return int(rng.binomial(n, p))
    c = int(np.floor(p * n + 0.5))
    return min(n, max(1, c))


def level_grid(n_levels: int, K: int, allocation: str = "linear") -> np.ndarray:
    """Decreasing inference grid ``K = k_0 > k_1 > ... > k_S = 0`` (int64, length
    ``n_levels + 1``) on the LINEAR training grid, i.e. ``k_s / K`` is the mask
    fraction remaining after ``s`` of ``S = n_levels`` reverse steps.

    ``'linear'``: equally spaced in ``k``, ``k_s = round(K (1 - s/S))``. Every step
    reveals the same fraction ``1/S`` of all tokens.
    ``'cosine'``: MaskGIT allocation, ``k_s = round(K cos(pi/2 * s/S))``: the mask
    fraction after step ``s`` is the cosine schedule's ``alpha`` sampled at equally
    spaced grid points ``s K / S``.  The reveal rate ``(pi/2) sin(pi s/(2S))`` grows
    with ``s``, so few tokens are revealed early and many late.  This is
    an inference-only allocation: the network is trained on the linear grid and is
    simply queried at these mask fractions.

    Rounding collisions (cosine, early steps, where consecutive targets differ by
    less than one) are resolved by lowering the colliding level to the previous
    level minus one (a backward pass then restores anything pushed below the
    ``k_S = 0`` endpoint). Levels whose rounded targets already decrease strictly
    are left unchanged.  Guarantees:
    ``grid[0] == K``, ``grid[-1] == 0``, strictly decreasing. Requires
    ``1 <= n_levels <= K`` (otherwise no such grid exists). ``n_levels == K`` gives
    ``K, K-1, ..., 0`` for both allocations.
    """
    if allocation not in ALLOCATIONS:
        raise ValueError(f"allocation must be one of {ALLOCATIONS}, got {allocation!r}")
    K = int(K)
    S = int(n_levels)
    if K < 1:
        raise ValueError(f"K must be >= 1, got {K}")
    if not 1 <= S <= K:
        raise ValueError(f"n_levels must lie in [1, K={K}], got {S}")
    s = np.arange(S + 1, dtype=np.float64) / S
    if allocation == "linear":
        target = K * (1.0 - s)
    else:
        target = K * np.cos(0.5 * np.pi * s)
    grid = np.rint(target).astype(np.int64)
    grid[0], grid[-1] = K, 0
    for i in range(1, S + 1):                 # forward: strictly decreasing
        grid[i] = min(grid[i], grid[i - 1] - 1)
    grid[-1] = 0
    for i in range(S - 1, -1, -1):            # backward: repair anything pushed below
        grid[i] = max(grid[i], grid[i + 1] + 1)
    assert grid[0] == K and grid[-1] == 0 and np.all(np.diff(grid) < 0)
    return grid
