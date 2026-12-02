"""Proposal machinery of the controlled reverse process.

This module owns everything that turns the denoiser's categoricals into a
*proposed block* of token fixings:

* :meth:`Proposer.predict` -- ONE batched denoiser call for a list of
  :class:`~cgmde.state.PartialState` of the SAME instance, charged to
  ``timers['model']``, with a cache keyed on the state's ``(fixed,
  admissibility)`` pair, so the network is never recomputed when the committed
  state has not changed.
* :meth:`Proposer.proposal_distribution` -- the explicit proposal distribution

      p~_t(a) proportional to p_theta,t(a)^(1/T) * 1[a admissible] * exp(-eta g_t(a)),

  in float64 (float32 Gumbel-max silently lowers the temperature),
  with ``T = cfg.temperature`` and ``eta = cfg.guidance_eta`` (0 by default).
* :meth:`Proposer.order` -- the reveal order (confidence / entropy /
  Gumbel-noisy confidence, or a uniform random permutation for the samplers
  that are meant to follow the model's own law).
* :meth:`Proposer.reveal_count` -- how many tokens this reverse step reveals
  (:func:`cgmde.diffusion.reveal_count`), capped by
  ``B_max = max(block_cap_abs, ceil(block_cap_frac * n_tokens))``.
* :meth:`Proposer.build_block` -- incremental block building inside a snapshot:
  draw a candidate, apply it as a voluntary decision through
  :meth:`cgmde.propagate.Propagator.try_block` (which propagates to a fixpoint),
  renormalise the cached scores over the surviving candidates, continue.

With ``ProposalConfig.source != "model"`` (the network-free control) :meth:`Proposer.predict`
never builds a graph nor calls the network: a PRIOR (root-LP values, the residual LP of the current
state, a label-density marginal or a flat distribution) takes the denoiser's place and goes through
exactly the same sanitising, caching, proposal, ordering and block building.

Two rules are enforced here:

1. **The denoiser's output on a VISIBLE token is never read.**  The loss never
   supervises it, so it is meaningless.  :meth:`predict` overwrites every
   visible token's log-probabilities with ``-inf`` and its statistics with 0
   *before* anything else sees them. A model that returns ``NaN`` there cannot
   influence any decision.
2. **Rejected proposals are charged.**  Model, propagation and LP time are
   charged to :class:`~cgmde.utils.budget.Timers` whether or not the block
   survives. The caller (``cgmde.controller.decode``) does the same for the LP.

Everything stochastic takes an explicit ``numpy.random.Generator``.  Torch is
used only for the forward pass. All sampling arithmetic is float64 numpy.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, NamedTuple, Sequence

import numpy as np
import torch

from cgmde.config import PRIOR_SOURCES, ProposalConfig
from cgmde.diffusion import Schedule
from cgmde.diffusion import reveal_count as _diffusion_reveal_count
from cgmde.features import FeatureConfig, StaticFeatures, build_graph_dict
from cgmde.instance import VAR_TOKEN
from cgmde.model.batch import GraphBatch
from cgmde.model.denoiser import Denoiser
from cgmde.propagate import Propagator
from cgmde.solver.lp import ResidualLP
from cgmde.state import PartialState
from cgmde.status import PRUNE, Evidence
from cgmde.utils.budget import Timers

__all__ = ["TokenPrediction", "BlockProposal", "Proposer", "CONFIDENCES", "REVEAL_POLICIES"]

#: Confidence scores usable as ``ProposalConfig.confidence``.
CONFIDENCES = ("top_prob", "entropy", "gumbel_top_prob")
#: Reveal policies usable as ``ProposalConfig.reveal_policy``.
REVEAL_POLICIES = ("fixed_confidence", "binomial_random", "exact_one_token")

_NEG_INF = -np.inf


# ---------------------------------------------------------------------------
@dataclass
class TokenPrediction:
    """The denoiser's output on one state, in float64, safe to read everywhere.

    ``log_p`` is the per-token log-softmax over that token's candidates in the
    flat candidate layout of :class:`~cgmde.features.StaticFeatures`
    (``-inf`` on inadmissible candidates and on EVERY candidate of a visible
    token).  ``entropy`` (nats), ``top_prob`` and ``n_admissible`` are per
    token. The first two are 0 for a visible token.  ``tok_masked`` is the mask
    the prediction was made under and ``from_cache`` says whether this
    prediction reused an earlier network call.
    """

    log_p: np.ndarray            # (N_cand,) float64
    entropy: np.ndarray          # (T,) float64
    top_prob: np.ndarray         # (T,) float64
    n_admissible: np.ndarray     # (T,) int64
    tok_masked: np.ndarray       # (T,) bool
    from_cache: bool = False
    info: dict[str, Any] = field(default_factory=dict)


class BlockProposal(NamedTuple):
    """Result of :meth:`Proposer.build_block`.

    ``block`` are the ``(token, candidate)`` pairs that were ACCEPTED and are
    applied to the state (with all their propagated implications).
    ``mark`` is the trail mark taken before the first of them, so
    ``state.rollback(mark)`` undoes the whole block exactly. ``confidences``
    are the commit confidences (the probability the proposal distribution gave
    the sampled candidate, renormalised over the candidates that were still
    admissible at draw time), one per accepted pair. ``evidence`` is the
    propagation evidence of the last applied token (``None`` for an empty
    block) or the ``PRUNE`` that stopped the block. ``prop_prunes`` counts the
    tokens whose fixing was rolled back because propagation refuted it.
    ``cover_tokens`` are the tokens of ``block`` placed by a cover-aware decision
    (the others were drawn from the model), for the per-chain provenance counts.
    """

    block: list[tuple[int, int]]
    mark: int
    confidences: list[float]
    evidence: Evidence | None
    prop_prunes: int
    n_cover: int = 0                  # cover-aware decisions in this block (ProposalConfig.cover_decisions)
    cover_tokens: tuple[int, ...] = ()


# ---------------------------------------------------------------------------
class Proposer:
    """Denoiser-driven proposal of token blocks for one instance.

    ``model`` is a trained (or untrained) :class:`~cgmde.model.denoiser.Denoiser`,
    ``static`` the instance's :class:`~cgmde.features.StaticFeatures`, ``cfg`` the
    :class:`~cgmde.config.ProposalConfig`, ``feat_cfg`` the feature configuration
    the static features were built with, ``device`` the torch device and
    ``timers`` the :class:`~cgmde.utils.budget.Timers` that every network call is
    charged to.  ``K`` is the training grid size (the levels handed to
    :meth:`reveal_count` live on it).  ``lp_root`` is the optional root-LP triple
    ``(x, duals, reduced_costs)`` used by the objective-guidance tilt (only read
    when ``cfg.guidance_eta != 0``).

    The proposer is stateless with respect to the decoding attempt except for
    the prediction cache and the counters ``model_calls`` / ``cache_hits`` /
    ``prior_calls``. :meth:`reset_cache` clears the cache
    (the counters are kept, so a caller can take deltas across attempts).

    **Network-free control** (``cfg.source != "model"``). :meth:`predict` then
    replaces the network by a PRIOR, built as raw flat log-probabilities and passed
    through the same :meth:`_make_prediction` (visible and inadmissible candidates
    ``-inf``, renormalisation) and the same cache, so temperature, guidance (for
    ``source = "marginal"`` with ``guidance_signal = "objective"`` and
    ``guidance_eta > 0`` it is an objective-greedy prior), reveal order,
    cover decisions, propagation and the LP check apply unchanged. ``model`` is never
    touched (it may be ``None``), ``model_calls`` and ``timers['model']`` stay 0,
    every prior built for a fresh state counts in ``prior_calls`` and is charged to
    ``timers['other']`` (the residual-LP solve of ``lp_residual`` to
    ``timers['lp']``). The priors, with ``eps = cfg.prior_eps`` and ``x`` an LP point:

    * ``"lp"`` -- ``x`` = the root LP (``lp_root[0]``). A VAR token of variable ``i``
      gets ``p(v) ~ max(eps, 1 - |v - x_i|)``, a binary one exactly
      ``p(1) = clip(x_i, eps, 1 - eps)``. A GROUP token's alternative ``v`` gets
      ``p ~ max(eps, x_v)``.
    * ``"lp_residual"`` -- the same map from the residual LP re-solved on the CURRENT
      state's working bounds at every fresh state (:meth:`ResidualLP.solve_x`, time
      limit ``prior_lp_time_limit``), falling back to the root-LP prior when that
      solve fails (counted in ``prior_lp_fallbacks``).
    * ``"marginal"`` -- a binary VAR token gets ``p(1) = cfg.prior_rho`` (to be set from
      the TRAIN pools' label density), every other token is uniform.
    * ``"uniform"`` -- every candidate equal.

    The two LP sources raise ``ValueError`` when no root-LP solution is given.

    PITFALL: a STATIC prior (``lp``, ``marginal``, ``uniform``) is the same at every
    level. Only admissibility, which propagation changes, differs between states. With
    the confidence order a 64-level chain therefore reveals tokens in (nearly) the order
    a 1-level chain does and equals it up to random tie-breaks: it is a model-free
    one-level chain. ``lp_residual`` is the ITERATIVE
    model-free control, since its prior is re-computed from each state.

    ``record_draft`` (a plain attribute, ``False`` by default) makes
    :meth:`build_block` keep in ``last_draft`` every ``(token, candidate)`` pair
    it DREW in its most recent call, in draw order, whether or not the pair
    survived: the cover-aware decisions, the model draws, and also the draw that
    propagation refuted (in-block) or the whole block that was rolled back
    (``in_block_propagation = False``).  It is the only record of a pruned
    block's values, which the state no longer holds after the rollback
    (`cgmde.eval.run.decode_samples` ``return_drafts``).  Recording draws no
    random numbers and touches no state, so the chain is identical either way.
    While it is off ``last_draft`` is never written.
    """

    def __init__(self, model: Denoiser, static: StaticFeatures, cfg: ProposalConfig,
                 feat_cfg: FeatureConfig, device: torch.device | str, timers: Timers,
                 *, K: int = 64, lp_root: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
                 cache_size: int = 64, prior_lp_time_limit: float = 1.0):
        if cfg.reveal_policy not in REVEAL_POLICIES:
            raise ValueError(f"reveal_policy must be one of {REVEAL_POLICIES}, got {cfg.reveal_policy!r}")
        if cfg.confidence not in CONFIDENCES:
            raise ValueError(f"confidence must be one of {CONFIDENCES}, got {cfg.confidence!r}")
        if not (cfg.temperature > 0.0):
            raise ValueError("temperature must be > 0")
        source = str(getattr(cfg, "source", "model"))
        if source not in PRIOR_SOURCES:
            raise ValueError(f"source must be one of {PRIOR_SOURCES}, got {source!r}")
        self.model = model
        self.static = static
        self.cfg = cfg
        self.feat_cfg = feat_cfg
        self.device = torch.device(device)
        self.timers = timers
        self.schedule = Schedule(int(K))
        self.cache_size = int(cache_size)
        # layout -----------------------------------------------------------------
        self.tokens = static.tokens
        self.n_tokens = int(static.n_tokens)
        self.offsets = np.asarray(static.tok_offsets, dtype=np.int64)
        self.cand_tok = np.asarray(static.cand_tok, dtype=np.int64)
        self.n_cand = int(self.cand_tok.shape[0])
        self.block_cap = max(int(cfg.block_cap_abs), int(math.ceil(cfg.block_cap_frac * self.n_tokens)))
        self.block_cap = max(1, self.block_cap)
        # cover-aware decisions (ProposalConfig.cover_decisions) ----------------------
        self._cover: dict | None = None
        if int(getattr(cfg, "cover_decisions", 0)) > 0:
            self._cover = self._build_cover_index(static.inst)
        # objective guidance ------------------------------------------------------
        self._guide: np.ndarray | None = None
        if getattr(cfg, "guidance_signal", "reduced_cost") == "objective":
            self.set_objective_guidance(static.inst.c, float(static.obj_scale))
        elif lp_root is not None:
            self.set_guidance(lp_root[0], lp_root[2])
        # cache / counters --------------------------------------------------------
        self._cache: dict[bytes, TokenPrediction] = {}
        self.model_calls = 0
        self.cache_hits = 0
        # model-free prior (ProposalConfig.source) -----------------------------------
        self.source = source
        self.prior_calls = 0
        self.prior_lp_fallbacks = 0
        self.prior_lp_time_limit = float(prior_lp_time_limit)
        self._prior_static: np.ndarray | None = None
        self._prior_lp: ResidualLP | None = None
        if source != "model":
            self._init_prior(lp_root)
        # drafted pairs of the last build_block call (only written while record_draft is on)
        self.record_draft = False
        self.last_draft: list[tuple[int, int]] = []

    # -- guidance ---------------------------------------------------------------
    def set_guidance(self, lp_x: np.ndarray | None, reduced_costs: np.ndarray | None) -> None:
        """Cache the per-candidate objective-guidance score ``g`` of the proposal distribution.

        ``g_t(a) = clip(rc_i * (value(a) - x^LP_i) / s_guide, -G, G)`` for a VAR
        token on variable ``i`` and ``g_t(a) = clip(rc_v * (1 - x^LP_v) / s_guide,
        -G, G)`` for the alternative ``v`` of a GROUP token, with
        ``rc = c - A^T y`` the root-LP reduced costs, ``s_guide = max(1, max|rc|)``
        a deterministic instance scale and ``G = cfg.guidance_clip``.  Passing
        ``None`` disables the tilt (``eta`` is then irrelevant).
        """
        if lp_x is None or reduced_costs is None:
            self._guide = None
            return
        tk = self.tokens
        rc = np.asarray(reduced_costs, dtype=np.float64).ravel()
        x_lp = np.asarray(lp_x, dtype=np.float64).ravel()
        s_guide = max(1.0, float(np.max(np.abs(rc))) if rc.size else 1.0)
        g = np.zeros(self.n_cand, dtype=np.float64)
        for t in range(self.n_tokens):
            o0, o1 = int(self.offsets[t]), int(self.offsets[t + 1])
            cands = tk.cand_values[o0:o1]
            if tk.kind[t] == VAR_TOKEN:
                i = int(tk.var[t])
                g[o0:o1] = rc[i] * (cands.astype(np.float64) - x_lp[i])
            else:
                v = cands.astype(np.int64)
                g[o0:o1] = rc[v] * (1.0 - x_lp[v])
        self._guide = np.clip(g / s_guide, -float(self.cfg.guidance_clip), float(self.cfg.guidance_clip))

    def set_objective_guidance(self, c: np.ndarray, obj_scale: float) -> None:
        """Cache the OBJECTIVE guidance score (``ProposalConfig.guidance_signal = "objective"``).

        ``g_t(a) = clip(c_i * value(a) / s, -G, G)`` for a VAR token on variable ``i`` and
        ``g_t(a) = clip(c_v / s, -G, G)`` for the alternative ``v`` of a GROUP token, with ``c``
        the (minimisation) objective, ``s = max(1e-12, obj_scale)`` and ``G = cfg.guidance_clip``.
        The proposal renormalises per token, so only differences between a token's candidates
        matter: the tilt ``z - eta * g`` moves mass towards the cheaper values.
        """
        tk = self.tokens
        cc = np.asarray(c, dtype=np.float64).ravel()
        s = max(1e-12, float(obj_scale))
        g = np.zeros(self.n_cand, dtype=np.float64)
        for t in range(self.n_tokens):
            o0, o1 = int(self.offsets[t]), int(self.offsets[t + 1])
            cands = tk.cand_values[o0:o1]
            if tk.kind[t] == VAR_TOKEN:
                g[o0:o1] = cc[int(tk.var[t])] * cands.astype(np.float64)
            else:
                g[o0:o1] = cc[cands.astype(np.int64)]
        self._guide = np.clip(g / s, -float(self.cfg.guidance_clip), float(self.cfg.guidance_clip))

    # -- cover-aware decisions -------------------------------------------------------
    def _build_cover_index(self, inst) -> dict:
        """Covering / partitioning rows usable by :meth:`_cover_decisions`.

        A row qualifies when its sense is ``>=`` or ``=``, its right-hand side is positive, all its
        coefficients are positive and every variable in it is a binary VAR token with a candidate
        of value 1. Returns the qualifying rows' sub-matrix, its 0/1 pattern, the right-hand sides,
        and the variable -> token and token -> position-of-value-1 maps.
        """
        import scipy.sparse as sp
        from cgmde.instance import EQ, GE
        tk = self.tokens
        n = int(inst.A.shape[1])
        var_tok = np.full(n, -1, dtype=np.int64)
        pos1 = np.full(self.n_tokens, -1, dtype=np.int64)
        for t in range(self.n_tokens):
            if tk.kind[t] != VAR_TOKEN:
                continue
            cands = tk.cand_values[int(self.offsets[t]):int(self.offsets[t + 1])].astype(np.float64)
            if cands.size == 2 and set(cands.tolist()) == {0.0, 1.0}:
                var_tok[int(tk.var[t])] = t
                pos1[t] = int(np.nonzero(cands == 1.0)[0][0])
        A = inst.A.tocsr()
        ok_var = var_tok >= 0
        rows = []
        for r in range(A.shape[0]):
            if int(inst.sense[r]) not in (GE, EQ) or not float(inst.b[r]) > 0:
                continue
            cols = A.indices[A.indptr[r]:A.indptr[r + 1]]
            vals = A.data[A.indptr[r]:A.indptr[r + 1]]
            if cols.size >= 2 and np.all(vals > 0) and np.all(ok_var[cols]):
                rows.append(r)
        rows = np.asarray(rows, dtype=np.int64)
        Aq = A[rows] if rows.size else sp.csr_matrix((0, n))
        P = Aq.copy()
        P.data[:] = 1.0
        return {"rows": rows, "A": Aq.tocsr(), "P": P.tocsr(), "At": Aq.tocsc(),
                "b": np.asarray(inst.b, float)[rows], "var_tok": var_tok, "pos1": pos1}

    def _can_be_one(self, state: PartialState) -> np.ndarray:
        """Per variable: a free binary token whose value-1 candidate is still admissible."""
        C = self._cover
        vt = C["var_tok"]
        out = np.zeros(vt.size, dtype=bool)
        idx = np.nonzero(vt >= 0)[0]
        t = vt[idx]
        cand = self.offsets[t] + C["pos1"][t]
        out[idx] = (state.fixed[t] < 0) & state.adm[cand]
        return out

    def _resolve_cover_row(self, r: int, probs: np.ndarray, state: PartialState, propagator: Propagator,
                           rng: np.random.Generator) -> tuple[tuple[int, int] | None, float, Evidence | None, int]:
        """If cover row `r` is critical in the CURRENT state, set one of its supporters to 1.

        Critical: unsatisfied by the variables already fixed to 1 (minimum activity from
        `lb_work` below the right-hand side) and 2..`cover_max_support` free supporters whose
        value-1 candidate is admissible. The supporter is sampled with probability proportional to
        the proposal's probability of value 1 (uniform if all are zero) and applied through
        `try_block`. Returns ``(pair or None, confidence, evidence, n_pruned)``. The confidence is
        the same per-token quantity `_draw` records (the proposal's probability of value 1
        renormalised over the token's admissible candidates), so remask selection ranks it like any
        other committed token.
        """
        C = self._cover
        A = C["A"]
        lo, hi = A.indptr[r], A.indptr[r + 1]
        cols, vals = A.indices[lo:hi], A.data[lo:hi]
        if float(vals @ state.lb_work[cols]) >= float(C["b"][r]) - 1e-9:
            return None, 0.0, None, 0
        tt = C["var_tok"][cols]
        cand = self.offsets[tt] + C["pos1"][tt]
        can = (state.fixed[tt] < 0) & state.adm[cand]
        if not (2 <= int(can.sum()) <= int(self.cfg.cover_max_support)):
            return None, 0.0, None, 0
        toks, cands = tt[can], cand[can]
        w = probs[cands].astype(np.float64)
        tot = float(w.sum())
        w = w / tot if tot > 0 else np.full(toks.size, 1.0 / toks.size)
        k = min(int(np.searchsorted(np.cumsum(w), rng.random(), side="right")), toks.size - 1)
        t, a = int(toks[k]), int(C["pos1"][toks[k]])
        o0, o1 = int(self.offsets[t]), int(self.offsets[t + 1])
        wt = probs[o0:o1] * state.adm[o0:o1]
        conf = float(wt[a] / wt.sum()) if float(wt.sum()) > 0 else 0.0
        with self.timers.track("prop"):
            ev, m = propagator.try_block(state, [(t, a)])
        if ev.status == PRUNE:
            state.rollback(m)
            return None, 0.0, None, 1
        return (t, a), conf, ev, 0

    def _cover_decisions(self, probs: np.ndarray, state: PartialState, propagator: Propagator,
                         rng: np.random.Generator, limit: int
                         ) -> tuple[list[tuple[int, int]], list[float], Evidence | None, int]:
        """BLOCK-START pass: resolve up to `limit` rows that are critical before the block is drawn,
        fewest supporters first (random tie-break). The in-block hook (`_cover_hook`) catches the
        rows that become critical while the block is being built."""
        C = self._cover
        if C is None or limit <= 0 or C["rows"].size == 0:
            return [], [], None, 0
        smax = int(self.cfg.cover_max_support)
        act = C["A"] @ state.lb_work
        unsat = act < C["b"] - 1e-9
        cnt = C["P"] @ self._can_be_one(state).astype(np.float64)
        crit = np.nonzero(unsat & (cnt >= 2) & (cnt <= smax))[0]
        if crit.size == 0:
            return [], [], None, 0
        crit = crit[rng.permutation(crit.size)]
        crit = crit[np.argsort(cnt[crit], kind="stable")]
        block: list[tuple[int, int]] = []
        confs: list[float] = []
        evidence: Evidence | None = None
        pruned = 0
        for r in crit:
            if len(block) >= limit:
                break
            pair, conf, ev, pr = self._resolve_cover_row(int(r), probs, state, propagator, rng)
            pruned += pr
            if pair is not None:
                block.append(pair)
                confs.append(conf)
                evidence = ev
        return block, confs, evidence, pruned

    def _cover_hook(self, t: int, probs: np.ndarray, state: PartialState, propagator: Propagator,
                    rng: np.random.Generator) -> tuple[list[tuple[int, int]], list[float], Evidence | None, int]:
        """IN-BLOCK hook, called before token `t` is drawn: resolve every cover row containing `t`'s
        variable that is critical now. On a covering row, a supporter only disappears when a token
        of the row is set to 0, and this runs before each such draw, so a row cannot reach a single
        supporter (which propagation would force) without passing through a critical state here."""
        C = self._cover
        if C is None or self.tokens.kind[t] != VAR_TOKEN:
            return [], [], None, 0
        v = int(self.tokens.var[t])
        if C["var_tok"][v] != t:
            return [], [], None, 0
        At = C["At"]
        rows = At.indices[At.indptr[v]:At.indptr[v + 1]]
        block: list[tuple[int, int]] = []
        confs: list[float] = []
        evidence: Evidence | None = None
        pruned = 0
        for r in rows:
            pair, conf, ev, pr = self._resolve_cover_row(int(r), probs, state, propagator, rng)
            pruned += pr
            if pair is not None:
                block.append(pair)
                confs.append(conf)
                evidence = ev
        return block, confs, evidence, pruned

    # -- model-free priors (ProposalConfig.source) ---------------------------------
    def _init_prior(self, lp_root) -> None:
        """Per-candidate layout of the priors and the STATIC prior of ``cfg.source``.

        Caches, in the flat candidate layout: whether the candidate's token is a VAR token,
        the candidate's value (VAR) or variable index (GROUP), the variable whose LP value it
        reads, and whether its token is BINARY (a VAR token whose candidates are exactly
        ``{0, 1}``). ``_prior_static`` is the prior of ``lp`` / ``marginal`` / ``uniform`` and
        the root-LP fallback of ``lp_residual``.
        """
        tk = self.tokens
        ct = self.cand_tok
        vals = np.asarray(tk.cand_values, dtype=np.float64)
        kind = np.asarray(tk.kind)
        is_var = kind[ct] == VAR_TOKEN if self.n_cand else np.zeros(0, dtype=bool)
        tok_var = np.asarray(tk.var, dtype=np.int64)
        self._pc_is_var = is_var
        self._pc_val = vals
        self._pc_var = np.where(is_var, tok_var[ct], vals.astype(np.int64)) if self.n_cand \
            else np.zeros(0, dtype=np.int64)
        bin_tok = np.zeros(self.n_tokens, dtype=bool)
        if self.n_cand:
            sizes = np.diff(self.offsets)
            in01 = ((vals == 0.0) | (vals == 1.0)).astype(np.int64)
            bin_tok = ((kind == VAR_TOKEN) & (sizes == 2)
                       & (np.add.reduceat(in01, self.offsets[:-1]) == 2)
                       & (np.add.reduceat(vals, self.offsets[:-1]) == 1.0))
        self._pc_bin = bin_tok[ct] if self.n_cand else np.zeros(0, dtype=bool)
        src = self.source
        if src in ("lp", "lp_residual"):
            x = None if lp_root is None else lp_root[0]
            if x is None:
                raise ValueError(f"ProposalConfig.source={src!r} needs the root-LP solution, but no "
                                 f"lp_root was given (or the root LP failed)")
            self._prior_x_root = np.asarray(x, dtype=np.float64).ravel()
            self._prior_static = self._prior_from_x(self._prior_x_root)
        elif src == "marginal":
            rho = float(self.cfg.prior_rho)
            w = np.ones(self.n_cand, dtype=np.float64)
            b = self._pc_bin
            w[b] = np.where(self._pc_val[b] == 1.0, rho, 1.0 - rho)
            self._prior_static = self._normalised_log(w)
        else:   # uniform
            self._prior_static = self._normalised_log(np.ones(self.n_cand, dtype=np.float64))

    def _normalised_log(self, w: np.ndarray) -> np.ndarray:
        """Per-token log of ``w / sum_token(w)`` (``w > 0`` everywhere), flat float64."""
        if self.n_cand == 0:
            return np.zeros(0, dtype=np.float64)
        tot = np.add.reduceat(w, self.offsets[:-1])
        return np.log(w) - np.log(tot)[self.cand_tok]

    def _prior_from_x(self, x: np.ndarray) -> np.ndarray:
        """The LP prior (``source = "lp"``) of the LP point `x`, as flat log-probabilities.

        VAR token of variable ``i``: ``p(v) ~ max(eps, 1 - |v - x_i|)``. Binary VAR token:
        ``p(1) = clip(x_i, eps, 1 - eps)`` and ``p(0) = 1 - p(1)`` exactly. GROUP alternative
        ``v``: ``p ~ max(eps, x_v)``. A non-finite LP value gives weight ``eps``.
        """
        eps = float(self.cfg.prior_eps)
        if self.n_cand == 0:
            return np.zeros(0, dtype=np.float64)
        xv = np.asarray(x, dtype=np.float64).ravel()[self._pc_var]
        with np.errstate(invalid="ignore"):
            w = np.where(self._pc_is_var, 1.0 - np.abs(self._pc_val - xv), xv)
            w = np.where(np.isfinite(w), np.maximum(eps, w), eps)
            b = self._pc_bin
            p1 = np.clip(np.where(np.isfinite(xv[b]), xv[b], 0.5), eps, 1.0 - eps)
        w[b] = np.where(self._pc_val[b] == 1.0, p1, 1.0 - p1)
        return self._normalised_log(w)

    def _prior_log_p(self, state: PartialState) -> np.ndarray:
        """Raw flat log-probabilities of the prior on `state` (sanitised by :meth:`_make_prediction`)."""
        if self.source == "lp_residual":
            with self.timers.track("lp"):
                if self._prior_lp is None:
                    self._prior_lp = ResidualLP(self.static.inst)
                x = self._prior_lp.solve_x(state.lb_work, state.ub_work, self.prior_lp_time_limit)
            with self.timers.track("other"):
                if x is None:
                    self.prior_lp_fallbacks += 1
                    return self._prior_static
                return self._prior_from_x(x)
        with self.timers.track("other"):
            return self._prior_static

    # -- prediction --------------------------------------------------------------
    def reset_cache(self) -> None:
        """Drop the prediction cache (the counters are kept)."""
        self._cache.clear()

    @staticmethod
    def cache_key(state: PartialState) -> bytes:
        """Key identifying a state's denoiser input: everything the features read.

        Two states of the same instance with the same key produce bit-identical
        graph features, so one prediction serves both.  The key must
        therefore cover EVERY piece of :class:`~cgmde.state.PartialState` that
        :func:`cgmde.features.build_graph_dict` reads:

        * ``fixed`` and ``adm`` -- the visible values and candidate admissibility.
        * ``decision`` -- a per-variable dynamic feature ("this value was chosen,
          not implied").  Deciding token ``t`` and letting ``u`` follow gives the
          same ``(fixed, adm)`` as deciding ``u`` and letting ``t`` follow, but a
          different feature matrix and a different denoiser output.
        * The working bounds of the CONTINUOUS variables -- they enter the dynamic
          row features (fixed contribution, residual slack, tightness) and are not
          a function of the two arrays above.  Token variables need no entry: their
          bounds are the hull of their admissible candidates by construction.
        """
        parts = [state.fixed.tobytes(), state.adm.tobytes(), state.decision.tobytes()]
        cc = state.inst.cont_idx
        if cc.size:
            parts.append(state.lb_work[cc].tobytes())
            parts.append(state.ub_work[cc].tobytes())
        return b"|".join(parts)

    def predict(self, states: Sequence[PartialState]) -> list[TokenPrediction]:
        """One batched denoiser call for `states` (all of the SAME instance).

        Guarantees: at most ONE forward pass per call, covering exactly the
        distinct states that are not in the cache. The whole call (graph
        construction, collation and forward) is charged to ``timers['model']``.
        States whose key is already cached cost nothing and increment
        ``cache_hits``. The returned log-probabilities are float64, finite or
        ``-inf``, never ``NaN``, exactly ``-inf`` on inadmissible candidates and
        on every candidate of a VISIBLE token, and sum to 1 per masked token with
        at least one admissible candidate.  The model's training mode is
        restored.  `states` must be non-empty.

        With ``cfg.source != "model"`` the same guarantees hold for the PRIOR that replaces
        the network (class docstring): no graph is built, the model is not called,
        ``model_calls`` and ``timers['model']`` are untouched, and each fresh state costs one
        ``prior_calls`` (charged to ``timers['other']``, plus ``timers['lp']`` for the
        residual LP of ``lp_residual``).
        """
        if len(states) == 0:
            raise ValueError("predict needs at least one state")
        keys = [self.cache_key(s) for s in states]
        fresh: dict[bytes, int] = {}
        for i, k in enumerate(keys):
            if k not in self._cache and k not in fresh:
                fresh[k] = i
        self.cache_hits += len(states) - len(fresh)
        if fresh:
            idx = list(fresh.values())
            if self.source != "model":
                # model-free control: the prior takes the network's place (no graph, no forward)
                for i in idx:
                    self._cache[keys[i]] = self._make_prediction(self._prior_log_p(states[i]), states[i])
                    self.prior_calls += 1
            else:
                with self.timers.track("model"):
                    graphs = []
                    for i in idx:
                        g = build_graph_dict(self.static, states[i], cfg=self.feat_cfg)
                        if not self.cfg.admissible_filter:
                            # without the filter the network may score candidates the state has refuted
                            g["cand_admissible"] = np.ones_like(g["cand_admissible"])
                        graphs.append(g)
                    batch = GraphBatch.collate(graphs, self.device)
                    was_training = self.model.training
                    self.model.eval()
                    try:
                        with torch.no_grad():
                            lp = self.model.log_probs(batch)
                        lp_np = lp.detach().to("cpu", torch.float64).numpy()
                    finally:
                        self.model.train(was_training)
                self.model_calls += 1
                for j, i in enumerate(idx):
                    chunk = lp_np[j * self.n_cand:(j + 1) * self.n_cand]
                    self._cache[keys[i]] = self._make_prediction(chunk, states[i])
            if len(self._cache) > self.cache_size:
                keep = set(keys)
                for k in list(self._cache):
                    if k not in keep and len(self._cache) > self.cache_size:
                        del self._cache[k]
        out = []
        for i, k in enumerate(keys):
            pred = self._cache[k]
            out.append(TokenPrediction(pred.log_p, pred.entropy, pred.top_prob, pred.n_admissible,
                                       pred.tok_masked, from_cache=k not in fresh, info=pred.info))
        return out

    def _make_prediction(self, log_p: np.ndarray, state: PartialState) -> TokenPrediction:
        """Sanitise raw log-probabilities into a :class:`TokenPrediction` (float64).

        Non-finite values become ``-inf``, inadmissible candidates become ``-inf``
        (when ``cfg.admissible_filter``), every candidate of a VISIBLE token becomes
        ``-inf``, and what is left is re-normalised per token in float64.
        """
        T, off = self.n_tokens, self.offsets
        z = np.asarray(log_p, dtype=np.float64).copy()
        z[~np.isfinite(z)] = _NEG_INF
        masked = np.asarray(state.fixed < 0, dtype=bool)
        if self.cfg.admissible_filter:
            z[~state.adm] = _NEG_INF
        n_bad = int(np.count_nonzero(~np.isfinite(np.asarray(log_p, dtype=np.float64))[masked[self.cand_tok]]))
        z[~masked[self.cand_tok]] = _NEG_INF            # never read the model on a visible token
        entropy = np.zeros(T, dtype=np.float64)
        top = np.zeros(T, dtype=np.float64)
        if T:
            mx = np.maximum.reduceat(z, off[:-1])
            live = np.isfinite(mx)
            sh = np.where(live[self.cand_tok], z - np.where(live, mx, 0.0)[self.cand_tok], _NEG_INF)
            w = np.where(np.isfinite(sh), np.exp(sh), 0.0)
            tot = np.add.reduceat(w, off[:-1])
            safe = np.where(tot > 0, tot, 1.0)
            z = np.where(np.isfinite(sh), sh - np.log(safe)[self.cand_tok], _NEG_INF)
            p = np.where(np.isfinite(z), np.exp(z), 0.0)
            plogp = p * np.where(p > 0, z, 0.0)          # 0 log 0 = 0, never 0 * -inf
            entropy = np.maximum(0.0, -np.add.reduceat(plogp, off[:-1]))
            top = np.maximum.reduceat(p, off[:-1])
            entropy[~live] = 0.0
            top[~live] = 0.0
        return TokenPrediction(log_p=z, entropy=entropy, top_prob=top,
                               n_admissible=np.asarray(state.n_adm, dtype=np.int64).copy(),
                               tok_masked=masked, info={"n_non_finite_masked": n_bad})

    # -- proposal distribution ----------------------------------------------------
    def proposal_distribution(self, pred: TokenPrediction, state: PartialState,
                              lp_guidance: np.ndarray | None = None) -> np.ndarray:
        """The flat proposal ``p~`` over all candidates, float64.

        ``p~_t(a) ∝ p_theta,t(a)^(1/T) · 1[a admissible in `state`] · exp(-eta·g_t(a))``,
        renormalised per token.  Guarantees: shape ``(N_cand,)``, all entries
        finite and ``>= 0``, exactly 0 on inadmissible candidates and on every
        candidate of a visible token, and each masked token's entries sum to 1
        (to float64 rounding) unless the model gave it no admissible mass at all,
        in which case they are uniform over its currently admissible candidates
        (a proposal must always exist, and soundness is the propagator's business).
        `lp_guidance` overrides the cached guidance scores (same flat layout).
        """
        T, off = self.n_tokens, self.offsets
        w = np.zeros(self.n_cand, dtype=np.float64)
        if T == 0:
            return w
        temp = float(self.cfg.temperature)
        z = pred.log_p / temp if temp != 1.0 else pred.log_p
        eta = float(self.cfg.guidance_eta)
        g = self._guide if lp_guidance is None else np.asarray(lp_guidance, dtype=np.float64)
        if eta != 0.0 and g is not None:
            z = z - eta * np.clip(g, -float(self.cfg.guidance_clip), float(self.cfg.guidance_clip))
        adm = state.adm if self.cfg.admissible_filter else np.ones(self.n_cand, dtype=bool)
        masked = np.asarray(state.fixed < 0, dtype=bool)
        live_c = np.isfinite(z) & adm & masked[self.cand_tok]
        mx = np.full(T, _NEG_INF)
        zz = np.where(live_c, z, _NEG_INF)
        mx = np.maximum.reduceat(zz, off[:-1])
        ok = np.isfinite(mx)
        w[live_c] = np.exp(zz[live_c] - mx[self.cand_tok[live_c]])
        tot = np.add.reduceat(w, off[:-1])
        # tokens the model gave no mass: uniform over the admissible candidates
        dead = masked & (~ok | (tot <= 0.0))
        if dead.any():
            fill = dead[self.cand_tok] & adm
            w[fill] = 1.0
            tot = np.add.reduceat(w, off[:-1])
        w[~masked[self.cand_tok]] = 0.0
        tot = np.add.reduceat(w, off[:-1])
        safe = np.where(tot > 0, tot, 1.0)
        return w / safe[self.cand_tok]

    # -- ordering -----------------------------------------------------------------
    def order(self, pred: TokenPrediction, state: PartialState, rng: np.random.Generator) -> np.ndarray:
        """Masked tokens in reveal order (int64, most confident first).

        ``cfg.reveal_policy`` ``'binomial_random'`` and ``'exact_one_token'`` use a
        UNIFORM RANDOM permutation -- those two samplers are meant to follow the
        model's own law, and any confidence ordering would break it.
        Otherwise the order is by decreasing ``cfg.confidence``:

        * ``'top_prob'`` -- the largest candidate probability (MaskGIT / LLaDA).
        * ``'entropy'`` -- normalised certainty ``1 - H/log|A|``, 1 for
          a singleton admissible set.
        * ``'gumbel_top_prob'`` -- ``log(top_prob) + gumbel_scale · (mask fraction) ·
          Gumbel(0,1)``: the noise is annealed away as the state fills up.

        Ties are broken uniformly at random (never by token index).  Only masked
        tokens appear. The model's output on visible tokens is never consulted.
        """
        masked = np.nonzero(state.fixed < 0)[0]
        if masked.size == 0:
            return masked.astype(np.int64)
        perm = rng.permutation(masked.size)               # random tie-break / random order
        masked = masked[perm]
        if self.cfg.reveal_policy in ("binomial_random", "exact_one_token"):
            return masked.astype(np.int64)
        n_adm = np.maximum(pred.n_admissible[masked].astype(np.float64), 1.0)
        top = pred.top_prob[masked]
        if self.cfg.confidence == "top_prob":
            score = top
        elif self.cfg.confidence == "entropy":
            logA = np.log(n_adm)
            score = np.where(logA > 0, 1.0 - pred.entropy[masked] / np.where(logA > 0, logA, 1.0), 1.0)
        else:   # gumbel_top_prob
            with np.errstate(divide="ignore"):
                base = np.log(np.maximum(top, 1e-300))
            u = rng.random(masked.size)
            gumbel = -np.log(-np.log(np.clip(u, 1e-300, 1.0 - 1e-16)))
            score = base + float(self.cfg.gumbel_scale) * float(state.mask_fraction()) * gumbel
        return masked[np.argsort(-score, kind="stable")].astype(np.int64)

    # -- reveal count --------------------------------------------------------------
    def reveal_count(self, n_masked: int, k: int, l: int, rng: np.random.Generator) -> int:
        """Tokens to reveal for the reverse step ``k -> l`` (capped by ``B_max``).

        ``'fixed_confidence'`` uses the MaskGIT/LLaDA fixed count
        ``round(r_{k->l} · |M|)`` (at least 1), ``'binomial_random'`` the model's own
        kernel ``Binomial(|M|, r_{k->l})`` and ``'exact_one_token'`` exactly one
        token per network call (an exact reference sampler).  The result is clipped to ``[0, min(n_masked, B_max)]`` with
        ``B_max = max(block_cap_abs, ceil(block_cap_frac · n_tokens))``. It is 0
        only when ``n_masked == 0``.
        """
        n = int(n_masked)
        if n <= 0:
            return 0
        if self.cfg.reveal_policy == "exact_one_token":
            return 1
        policy = "binomial" if self.cfg.reveal_policy == "binomial_random" else "fixed"
        c = _diffusion_reveal_count(rng, n, int(k), int(l), self.schedule, policy=policy)
        c = min(int(c), n, self.block_cap)
        return max(1, c) if n > 0 else 0

    # -- block building ---------------------------------------------------------------
    def build_block(self, pred: TokenPrediction, state: PartialState, propagator: Propagator,
                    n_reveal: int, rng: np.random.Generator, *, order: np.ndarray | None = None,
                    lp_guidance: np.ndarray | None = None) -> BlockProposal:
        """Build one proposed block incrementally inside a snapshot.

        For the tokens in :meth:`order` (or `order` if given), while fewer than
        `n_reveal` have been accepted: renormalise the CACHED proposal over the
        candidates that are still admissible in `state`, draw one of them exactly
        in float64, and apply it as a voluntary decision through
        :meth:`Propagator.try_block` (which propagates to a fixpoint and is
        charged to ``timers['prop']``).  A ``PRUNE`` rolls that single token back
        and ends the block. Everything accepted before it stays applied.

        With ``cfg.in_block_propagation = False`` the whole block is drawn from the
        cached scores without any intermediate propagation and applied with one
        :meth:`try_block`. A ``PRUNE`` then rolls the ENTIRE block back and the
        returned block is empty (the factorised block draw, without feedback).

        Guarantees: the returned ``mark`` is a trail mark taken before any change,
        so ``state.rollback(mark)`` restores the state exactly. The accepted pairs
        are applied to `state` together with their implications. Tokens that
        became implied while the block was built are skipped (never re-decided).
        An immutable or already fixed token is never touched. The model's output
        on a visible token is never read.  With ``record_draft`` on, ``last_draft``
        is reset at the start of every call and receives each drawn pair before it
        is applied (class docstring).
        """
        mark = state.snapshot()
        record = self.record_draft
        if record:
            self.last_draft = []
        if n_reveal <= 0:
            return BlockProposal([], mark, [], None, 0)
        probs = self.proposal_distribution(pred, state, lp_guidance)
        seq = self.order(pred, state, rng) if order is None else np.asarray(order, dtype=np.int64)
        block: list[tuple[int, int]] = []
        confs: list[float] = []
        evidence: Evidence | None = None
        prop_prunes = 0
        # cover-aware decisions first (already applied and propagated, part of this block)
        n_cover = 0
        cover_toks: list[int] = []
        if self._cover is not None:
            cb, cc, cev, cpr = self._cover_decisions(probs, state, propagator, rng,
                                                     int(self.cfg.cover_decisions))
            block += cb
            confs += cc
            n_cover = len(cb)
            cover_toks += [t for t, _ in cb]
            prop_prunes += cpr
            if record:
                self.last_draft += cb
            if cev is not None:
                evidence = cev
        # cover decisions do not use up the block's reveal budget: they are the controller's
        # choices, and the model still reveals `n_reveal` tokens of its own
        n_model = 0
        if not self.cfg.in_block_propagation:
            rest: list[tuple[int, int]] = []
            for t in seq:
                if len(rest) >= n_reveal:
                    break
                t = int(t)
                if state.fixed[t] >= 0:
                    continue
                a, p = self._draw(probs, state, t, rng)
                if a < 0:
                    continue
                rest.append((t, a))
                confs.append(p)
            if not rest:
                if not block:
                    return BlockProposal([], mark, [], None, 0)
                return BlockProposal(block, mark, confs, evidence, prop_prunes, n_cover, tuple(cover_toks))
            if record:                                # before try_block: a PRUNE rolls it all back
                self.last_draft += rest
            with self.timers.track("prop"):
                evidence, m = propagator.try_block(state, rest)
            if evidence.status == PRUNE:
                state.rollback(mark)                  # the whole block, cover decisions included
                return BlockProposal([], mark, [], evidence, 1 + prop_prunes)
            return BlockProposal(block + rest, mark, confs, evidence, prop_prunes, n_cover, tuple(cover_toks))

        for t in seq:
            if n_model >= n_reveal:
                break
            t = int(t)
            if state.fixed[t] >= 0:                 # became implied by propagation: never re-decide
                continue
            if self._cover is not None:
                cb, cc, cev, cpr = self._cover_hook(t, probs, state, propagator, rng)
                if cb:
                    block += cb
                    confs += cc
                    n_cover += len(cb)
                    cover_toks += [u for u, _ in cb]
                    evidence = cev
                    if record:
                        self.last_draft += cb
                prop_prunes += cpr
                if state.fixed[t] >= 0:             # decided or implied by a cover decision
                    continue
            a, p = self._draw(probs, state, t, rng)
            if a < 0:
                continue
            if record:
                self.last_draft.append((t, a))
            with self.timers.track("prop"):
                ev, m = propagator.try_block(state, [(t, a)])
            if ev.status == PRUNE:
                state.rollback(m)
                prop_prunes += 1
                evidence = ev
                break
            evidence = ev
            block.append((t, a))
            confs.append(p)
            n_model += 1
        return BlockProposal(block, mark, confs, evidence, prop_prunes, n_cover, tuple(cover_toks))

    # -- sampling -------------------------------------------------------------------
    def _draw(self, probs: np.ndarray, state: PartialState, t: int,
              rng: np.random.Generator) -> tuple[int, float]:
        """Draw one candidate of token `t` from the cached proposal renormalised over
        the CURRENTLY admissible candidates. Returns ``(position, probability)``.

        Exact float64 inverse-CDF sampling with one ``rng.random()`` draw.  Returns
        ``(-1, 0.0)`` only if the token has no candidate to draw at all.  When
        ``cfg.admissible_filter`` is off the renormalisation is skipped, so an
        already refuted candidate can be drawn on purpose.
        """
        o0, o1 = int(self.offsets[t]), int(self.offsets[t + 1])
        w = probs[o0:o1].astype(np.float64, copy=True)
        if self.cfg.admissible_filter:
            w *= state.adm[o0:o1]
        tot = float(w.sum())
        if tot <= 0.0:
            adm = state.adm[o0:o1] if self.cfg.admissible_filter else np.ones(o1 - o0, dtype=bool)
            if not adm.any():
                return -1, 0.0
            w = adm.astype(np.float64)
            tot = float(w.sum())
        cum = np.cumsum(w)
        u = float(rng.random()) * tot
        a = int(np.searchsorted(cum, u, side="right"))
        a = min(max(a, 0), w.size - 1)
        return a, float(w[a] / tot)
