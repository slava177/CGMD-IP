"""Bipartite graph features: static per instance, dynamic per partial state.

This module turns an :class:`~cgmde.instance.Instance` (once, "static") and a
partial assignment (per call, "dynamic") into the single-graph dict consumed by
:meth:`cgmde.model.batch.GraphBatch.from_numpy` / ``collate``.  Everything here is pure
numpy, deterministic, and free of environment-variable toggles: all options
live in :class:`FeatureConfig`.

Feature layout (widths are derived from the name lists, so use
:func:`feature_widths` or the ``F_*`` properties of :class:`StaticFeatures`):

Variable features ``var_feat`` (``F_var``) -- static block, LP block (present iff
``cfg.lp_features``), dynamic block::

    obj            c_i / max|c|                        (max|c| = 1 if c == 0)
    degree         log1p(deg_i) / 10
    lb, ub         bounds clipped to [-1e6, 1e6], divided by
                   bound_scale = max(1, max |finite clipped bound|). Finite bounds
                   therefore lie in [-1, 1], infinite ones saturate at +-10
    lb_inf, ub_inf 1 if the original bound is infinite
    is_int         integrality flag
    is_token       1 if the variable belongs to a decision token (0 for continuous
                   variables and for integer variables left out of the tokens)
    dom_size       log1p(number of domain values: |D| for a VAR token, 2 for a
                   categorical group member, 0 otherwise)
    lp_value       clipped LP value / bound_scale
    lp_frac        |x_lp - round(x_lp)| for integer variables (0 otherwise)
    lp_reduced     reduced cost (c - A^T y) / max|c|, clipped to [-10, 10]
    lp_at_lb, lp_at_ub   LP value within 1e-6 of the bound
    lp_present     1 if LP values were supplied, else 0 (then the LP block is 0)
    is_masked      1 if the owning token is MASK (0 for non-token variables)
    visible_value  (value - lo) / (hi - lo) over the token's domain hull [lo, hi]
                   for a visible VAR token (0.5 if lo == hi), the 0/1 value of the
                   alternative for a visible GROUP token, 0 when masked / no token
    adm_frac       admissible candidates / all candidates of the owning token
    is_decision    1 if the owning token was fixed by a voluntary decision

Row features ``con_feat`` (``F_con``) -- static, LP (iff ``cfg.lp_features``),
dynamic (iff ``cfg.dynamic_row_features``)::

    sense_le, sense_eq, sense_ge   one-hot row sense
    rhs            b_j / row_scale_j with row_scale_j = max(1e-9, max_i |a_ji|)
                   (row and rhs are CO-scaled, 1 for an empty row)
    degree         log1p(nnz_j) / 10
    lp_dual        y_j * row_scale_j / max|c|, clipped to [-10, 10]
    lp_slack       (b_j - A_j x_lp) / row_scale_j, clipped to [-10, 10]
    lp_present     1 if LP values were supplied
    fixed_contrib  sum over fixed variables (lb_work == ub_work) of a_ji x_i,
                   / row_scale_j, clipped to [-10, 10]
    slack_min      (b_j - minact_j) / row_scale_j clipped to [-10, 10]
                   (minact from the working bounds, -inf -> 10 with minact_inf = 1)
    slack_max      (maxact_j - b_j) / row_scale_j clipped likewise
    minact_inf, maxact_inf   1 if an infinite contribution makes the activity bound infinite
    frac_fixed     fraction of the row's variables that are fixed
    is_satisfied   1 if the row holds for EVERY completion within the working
                   bounds (LE: maxact <= b, GE: minact >= b, EQ: both, tolerance 1e-6)

Edge features ``edge_feat`` (``F_edge = 2``): ``a_ji / row_scale_j``, ``a_ji / col_scale_i``
with ``col_scale_i = max(1e-9, max_j |a_ji|)``.  Edges are the csr nonzeros of
``A`` in csr order (``edge_con`` non-decreasing).

Candidate features ``cand_feat`` (``F_cand = 5``), VAR tokens only (GROUP tokens
are all zeros by contract): scaled value ``(v - lo)/(hi - lo)``, ``is_lb``,
``is_ub``, ``(c_i / max|c|) * scaled value``, ``position / (|D| - 1)``
(0.5 for a single-candidate token).

Global features ``global_feat`` (``F_global = 3``): ``[mask fraction, log1p(n)/10,
log1p(m)/10]``.  Always emitted (so graphs can always be collated together).
The encoder only reads them when the model's ``use_global`` is on.

Two construction paths share :func:`build_graph_dict`:

* training (``state=None``): ``tok_mask`` (True = MASK) and ``x_visible`` (the
  clean solution) define the visible values. Visible tokens are admissible
  exactly at their clean candidate (as a :class:`~cgmde.state.PartialState`
  would record them), masked tokens keep every candidate unless
  ``cfg.propagate_training_states`` runs the propagator on the masked state
  (optionally with dual fixing and with the fixed tokens shown as visible
  implications: "Propagated training states" in :func:`build_graph_dict`).
  ``target`` defaults to the clean candidate positions. ``loss_weight`` is
  passed through.
* Inference (``state`` given): masks, admissibility, visible values, decision
  flags and working bounds all come from the ``PartialState`` public API.

Nothing derived from a masked token's clean value leaks into any feature: the
visible value is zeroed and the working bounds fall back to the domain hull.
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import scipy.sparse as sp

from cgmde.instance import EQ, GE, GROUP_TOKEN, LE, VAR_TOKEN, Instance, TokenSpec
from cgmde.propagate import Propagator
from cgmde.state import PartialState

__all__ = ["FeatureConfig", "StaticFeatures", "feature_widths", "var_feature_names",
           "con_feature_names", "EDGE_FEATURE_NAMES", "CAND_FEATURE_NAMES", "GLOBAL_FEATURE_NAMES",
           "build_static", "root_lp", "build_graph_dict", "encode_solution", "row_activity_bounds",
           "BOUND_CLIP", "FEATURE_CLIP", "SCALE_FLOOR"]

BOUND_CLIP = 1e6        #: bounds and LP values are clipped to [-BOUND_CLIP, BOUND_CLIP] before scaling
FEATURE_CLIP = 10.0     #: unbounded ratio features are clipped to [-FEATURE_CLIP, FEATURE_CLIP]
SCALE_FLOOR = 1e-9      #: row / column scales never fall below this
_ATOL = 1e-6            #: tolerance for "at bound" / "row satisfied" indicators


# ---------------------------------------------------------------------------
# configuration and widths
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class FeatureConfig:
    """Explicit feature options (recorded by callers, no environment toggles).

    ``lp_features``: include the root-LP block (variable value / fractionality /
    reduced cost, row dual / slack, presence flags).  ``dynamic_row_features``:
    include the per-state row block computed from the working bounds.
    ``propagate_training_states``: in the training path, run
    ``cgmde.propagate.Propagator`` on the masked state so that admissibility and
    working bounds match what the controller would see (default off).
    ``use_global``: the model reads the global features (mask fraction etc.). The
    features themselves are always emitted.
    ``train_state_dual_fixing`` / ``train_state_implied_visible`` (both need
    ``propagate_training_states``. ``ValueError`` otherwise): the training-state
    propagator runs with dual fixing, and / or masked tokens it fixed are shown as
    visible implications and leave the loss (see "Propagated training states" in
    :func:`build_graph_dict`).  Default off: the training path is then unchanged.
    """

    lp_features: bool = True
    dynamic_row_features: bool = True
    propagate_training_states: bool = False
    use_global: bool = False
    train_state_dual_fixing: bool = False
    train_state_implied_visible: bool = False

    def __post_init__(self) -> None:
        if (self.train_state_dual_fixing or self.train_state_implied_visible) and not self.propagate_training_states:
            raise ValueError("train_state_dual_fixing / train_state_implied_visible act only with "
                             "propagate_training_states=True")


_VAR_STATIC = ("obj", "degree", "lb", "ub", "lb_inf", "ub_inf", "is_int", "is_token", "dom_size")
_VAR_LP = ("lp_value", "lp_frac", "lp_reduced", "lp_at_lb", "lp_at_ub", "lp_present")
_VAR_DYNAMIC = ("is_masked", "visible_value", "adm_frac", "is_decision")
_CON_STATIC = ("sense_le", "sense_eq", "sense_ge", "rhs", "degree")
_CON_LP = ("lp_dual", "lp_slack", "lp_present")
_CON_DYNAMIC = ("fixed_contrib", "slack_min", "slack_max", "minact_inf", "maxact_inf", "frac_fixed",
                "is_satisfied")
EDGE_FEATURE_NAMES: tuple[str, ...] = ("a_row_scaled", "a_col_scaled")
CAND_FEATURE_NAMES: tuple[str, ...] = ("value_scaled", "is_lb", "is_ub", "obj_value_scaled", "position")
GLOBAL_FEATURE_NAMES: tuple[str, ...] = ("mask_fraction", "log_n", "log_m")


def var_feature_names(cfg: FeatureConfig) -> list[str]:
    """Column names of ``var_feat`` for `cfg`, in order (static, LP block, dynamic)."""
    return list(_VAR_STATIC) + (list(_VAR_LP) if cfg.lp_features else []) + list(_VAR_DYNAMIC)


def con_feature_names(cfg: FeatureConfig) -> list[str]:
    """Column names of ``con_feat`` for `cfg`, in order (static, LP block, dynamic block)."""
    return (list(_CON_STATIC) + (list(_CON_LP) if cfg.lp_features else [])
            + (list(_CON_DYNAMIC) if cfg.dynamic_row_features else []))


def feature_widths(cfg: FeatureConfig) -> dict[str, int]:
    """``{'F_var', 'F_con', 'F_edge', 'F_cand', 'F_global'}`` for `cfg`.

    Guarantees: equals the widths of every dict produced by :func:`build_graph_dict`
    under the same `cfg`. The keys match :class:`cgmde.model.denoiser.DenoiserConfig`
    so ``DenoiserConfig(**feature_widths(cfg), use_global=cfg.use_global)`` is valid.
    """
    return {"F_var": len(var_feature_names(cfg)), "F_con": len(con_feature_names(cfg)),
            "F_edge": len(EDGE_FEATURE_NAMES), "F_cand": len(CAND_FEATURE_NAMES),
            "F_global": len(GLOBAL_FEATURE_NAMES)}


# ---------------------------------------------------------------------------
# static features
# ---------------------------------------------------------------------------
@dataclass
class StaticFeatures:
    """Per-instance tensors computed once (charged under ``init`` by the caller).

    Static column blocks of the variable / row features (``var_static``,
    ``con_static``, including the LP block when configured), the edge list and
    features, the token / candidate layout and scales.  The dynamic blocks are
    appended by :func:`build_graph_dict`. The full widths are the ``F_*``
    properties.  The instance and its :class:`TokenSpec` are kept by reference
    (never modified).
    """

    inst: Instance
    tokens: TokenSpec
    cfg: FeatureConfig
    var_static: np.ndarray        # (n, F_vs) float32
    con_static: np.ndarray        # (m, F_cs) float32
    edge_var: np.ndarray          # (E,) int64  variable end of each nonzero (csr order)
    edge_con: np.ndarray          # (E,) int64  row end of each nonzero
    edge_feat: np.ndarray         # (E, F_edge) float32
    tok_kind: np.ndarray          # (T,) int8
    cand_tok: np.ndarray          # (N_cand,) int64
    cand_var: np.ndarray          # (N_cand,) int64
    cand_feat_static: np.ndarray  # (N_cand, F_cand) float32
    row_scale: np.ndarray         # (m,) float64  max(1e-9, max_i |a_ji|)  (1 for an empty row)
    col_scale: np.ndarray         # (n,) float64  max(1e-9, max_j |a_ji|)  (1 for an empty column)
    obj_scale: float              # max|c| (1 if c == 0)
    bound_scale: float            # max(1, max |finite clipped bound|)
    has_lp: bool                  # LP values were supplied to build_static
    var_lo: np.ndarray            # (n,) float64  domain hull lower end (VAR token), 0 (group), lb otherwise
    var_hi: np.ndarray            # (n,) float64  domain hull upper end (VAR token), 1 (group), ub otherwise
    is_token: np.ndarray          # (n,) bool   variable belongs to a token
    tok_sizes: np.ndarray         # (T,) int64  candidates per token
    tok_offsets: np.ndarray       # (T+1,) int64
    # convenience copies for the dynamic row block
    _a: np.ndarray = field(repr=False)          # (E,) float64  csr data
    _con_deg: np.ndarray = field(repr=False)    # (m,) int64

    # -- widths ------------------------------------------------------------------
    @property
    def n(self) -> int:
        return int(self.var_static.shape[0])

    @property
    def m(self) -> int:
        return int(self.con_static.shape[0])

    @property
    def n_tokens(self) -> int:
        return int(self.tok_kind.shape[0])

    @property
    def F_var(self) -> int:
        return int(self.var_static.shape[1]) + len(_VAR_DYNAMIC)

    @property
    def F_con(self) -> int:
        return int(self.con_static.shape[1]) + (len(_CON_DYNAMIC) if self.cfg.dynamic_row_features else 0)

    @property
    def F_edge(self) -> int:
        return int(self.edge_feat.shape[1])

    @property
    def F_cand(self) -> int:
        return int(self.cand_feat_static.shape[1])

    @property
    def F_global(self) -> int:
        return len(GLOBAL_FEATURE_NAMES)

    def widths(self) -> dict[str, int]:
        """Same keys as :func:`feature_widths`. Equal to ``feature_widths(self.cfg)``."""
        return {"F_var": self.F_var, "F_con": self.F_con, "F_edge": self.F_edge,
                "F_cand": self.F_cand, "F_global": self.F_global}


def _log_degree(deg: np.ndarray) -> np.ndarray:
    return np.log1p(deg.astype(np.float64)) / 10.0


def _clip_feat(x: np.ndarray) -> np.ndarray:
    return np.clip(x, -FEATURE_CLIP, FEATURE_CLIP)


def _segment_max_abs(values: np.ndarray, segment_ids: np.ndarray, n_segments: int) -> np.ndarray:
    """max |values| per segment (0 for empty segments). segment_ids need not be sorted."""
    out = np.zeros(n_segments, dtype=np.float64)
    if values.size:
        np.maximum.at(out, segment_ids, np.abs(values))
    return out


def build_static(inst: Instance, cfg: FeatureConfig, lp_x: np.ndarray | None = None,
                 lp_duals: np.ndarray | None = None, lp_reduced: np.ndarray | None = None) -> StaticFeatures:
    """Compute the per-instance static features (module docstring for the columns).

    `lp_x`, `lp_duals`, `lp_reduced` come from :func:`root_lp` (or any LP of the
    relaxation) in the instance's variable / row order.  With ``cfg.lp_features``
    the LP block is present in any case: filled from the arrays when `lp_x` is
    given (``lp_present = 1``, missing duals / reduced costs are recomputed from
    each other when possible, else 0), all zeros with ``lp_present = 0`` otherwise.
    Without ``cfg.lp_features`` the LP arrays are ignored and the columns are
    absent.  Guarantees: every feature is finite and lies in
    ``[-FEATURE_CLIP, FEATURE_CLIP]``. Deterministic. ``inst`` is not modified.
    """
    A: sp.csr_matrix = inst.A
    m, n = A.shape
    tk = inst.tokens()
    a = np.asarray(A.data, dtype=np.float64)
    edge_var = np.asarray(A.indices, dtype=np.int64)
    con_deg = np.diff(A.indptr).astype(np.int64)
    edge_con = np.repeat(np.arange(m, dtype=np.int64), con_deg)
    var_deg = np.bincount(edge_var, minlength=n).astype(np.int64)

    # -- scales (co-scale rows and rhs) -------------------------------
    row_scale = _segment_max_abs(a, edge_con, m)
    row_scale[con_deg == 0] = 1.0
    row_scale = np.maximum(row_scale, SCALE_FLOOR)
    col_scale = _segment_max_abs(a, edge_var, n)
    col_scale[var_deg == 0] = 1.0
    col_scale = np.maximum(col_scale, SCALE_FLOOR)
    obj_scale = float(np.max(np.abs(inst.c))) if n and np.any(inst.c != 0) else 1.0
    lb_c = np.clip(inst.lb, -BOUND_CLIP, BOUND_CLIP)
    ub_c = np.clip(inst.ub, -BOUND_CLIP, BOUND_CLIP)
    lb_inf, ub_inf = ~np.isfinite(inst.lb), ~np.isfinite(inst.ub)
    finite_abs = np.concatenate([np.abs(lb_c[~lb_inf]), np.abs(ub_c[~ub_inf])])
    bound_scale = float(max(1.0, finite_abs.max())) if finite_abs.size else 1.0

    # -- token / candidate layout -----------------------------------------------------
    T = tk.n_tokens
    sizes = tk.sizes().astype(np.int64)
    cand_tok = np.repeat(np.arange(T, dtype=np.int64), sizes)
    kind_of_cand = tk.kind[cand_tok]
    is_var_cand = kind_of_cand == VAR_TOKEN
    cand_var = np.where(is_var_cand, tk.var[cand_tok], tk.cand_values).astype(np.int64)
    is_token = tk.var_token >= 0
    var_lo = np.where(np.isfinite(inst.lb), inst.lb, -BOUND_CLIP).astype(np.float64)
    var_hi = np.where(np.isfinite(inst.ub), inst.ub, BOUND_CLIP).astype(np.float64)
    dom_size = np.zeros(n, dtype=np.float64)
    var_tokens = np.flatnonzero(tk.kind == VAR_TOKEN)
    if var_tokens.size:
        vi = tk.var[var_tokens]
        var_lo[vi] = tk.cand_values[tk.offsets[var_tokens]]                # domains are sorted (np.unique)
        var_hi[vi] = tk.cand_values[tk.offsets[var_tokens + 1] - 1]
        dom_size[vi] = sizes[var_tokens]
    if (~is_var_cand).any():
        gv = tk.cand_values[~is_var_cand]                                   # group members are binary
        var_lo[gv], var_hi[gv], dom_size[gv] = 0.0, 1.0, 2.0

    # -- variable static block -----------------------------------------------------------
    cols: list[np.ndarray] = [
        inst.c / obj_scale, _log_degree(var_deg),
        _clip_feat(lb_c / bound_scale), _clip_feat(ub_c / bound_scale),
        lb_inf.astype(np.float64), ub_inf.astype(np.float64),
        inst.is_int.astype(np.float64), is_token.astype(np.float64), np.log1p(dom_size)]
    con_cols: list[np.ndarray] = [
        (inst.sense == LE).astype(np.float64), (inst.sense == EQ).astype(np.float64),
        (inst.sense == GE).astype(np.float64), inst.b / row_scale, _log_degree(con_deg)]

    has_lp = lp_x is not None
    if cfg.lp_features:
        if has_lp:
            x = np.asarray(lp_x, dtype=np.float64).reshape(n)
            y = None if lp_duals is None else np.asarray(lp_duals, dtype=np.float64).reshape(m)
            r = None if lp_reduced is None else np.asarray(lp_reduced, dtype=np.float64).reshape(n)
            if r is None and y is not None:
                r = inst.c - A.T @ y
            if y is None:
                y = np.zeros(m)
            if r is None:
                r = np.zeros(n)
            x_c = np.clip(np.nan_to_num(x, nan=0.0, posinf=BOUND_CLIP, neginf=-BOUND_CLIP), -BOUND_CLIP, BOUND_CLIP)
            frac = np.where(inst.is_int, np.abs(x_c - np.round(x_c)), 0.0)
            at_lb = (~lb_inf) & (np.abs(x_c - lb_c) <= _ATOL)
            at_ub = (~ub_inf) & (np.abs(x_c - ub_c) <= _ATOL)
            cols += [_clip_feat(x_c / bound_scale), frac, _clip_feat(np.nan_to_num(r) / obj_scale),
                     at_lb.astype(np.float64), at_ub.astype(np.float64), np.ones(n)]
            act = np.asarray(A @ x_c).ravel()
            con_cols += [_clip_feat(np.nan_to_num(y) * row_scale / obj_scale),
                         _clip_feat((inst.b - act) / row_scale), np.ones(m)]
        else:
            cols += [np.zeros(n)] * len(_VAR_LP)
            con_cols += [np.zeros(m)] * len(_CON_LP)
    var_static = np.stack(cols, axis=1).astype(np.float32) if n else np.zeros((0, len(cols)), np.float32)
    con_static = np.stack(con_cols, axis=1).astype(np.float32) if m else np.zeros((0, len(con_cols)), np.float32)

    # -- edges ------------------------------------------------------------------------------
    edge_feat = np.stack([a / row_scale[edge_con], a / col_scale[edge_var]], axis=1).astype(np.float32)
    edge_feat = edge_feat.reshape(a.size, len(EDGE_FEATURE_NAMES))

    # -- candidate features (VAR tokens, GROUP tokens zero by contract) -------------------
    cand_feat = np.zeros((cand_tok.size, len(CAND_FEATURE_NAMES)), dtype=np.float64)
    if is_var_cand.any():
        sel = np.flatnonzero(is_var_cand)
        v = tk.cand_values[sel].astype(np.float64)
        vi = cand_var[sel]
        lo, hi = var_lo[vi], var_hi[vi]
        span = hi - lo
        v_scaled = np.where(span > 0, (v - lo) / np.where(span > 0, span, 1.0), 0.5)
        pos = (sel - tk.offsets[cand_tok[sel]]).astype(np.float64)
        den = sizes[cand_tok[sel]] - 1
        cand_feat[sel, 0] = v_scaled
        cand_feat[sel, 1] = (v == lo)
        cand_feat[sel, 2] = (v == hi)
        cand_feat[sel, 3] = (inst.c[vi] / obj_scale) * v_scaled
        cand_feat[sel, 4] = np.where(den > 0, pos / np.where(den > 0, den, 1), 0.5)

    return StaticFeatures(
        inst=inst, tokens=tk, cfg=cfg, var_static=var_static, con_static=con_static,
        edge_var=edge_var, edge_con=edge_con, edge_feat=edge_feat,
        tok_kind=np.asarray(tk.kind, dtype=np.int8), cand_tok=cand_tok, cand_var=cand_var,
        cand_feat_static=cand_feat.astype(np.float32), row_scale=row_scale, col_scale=col_scale,
        obj_scale=obj_scale, bound_scale=bound_scale, has_lp=bool(has_lp), var_lo=var_lo, var_hi=var_hi,
        is_token=is_token, tok_sizes=sizes, tok_offsets=np.asarray(tk.offsets, dtype=np.int64),
        _a=a, _con_deg=con_deg)


# ---------------------------------------------------------------------------
# root LP relaxation (scipy HiGHS)
# ---------------------------------------------------------------------------
def root_lp(inst: Instance, time_limit: float | None = None
            ) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """Solve the LP relaxation with ``scipy.optimize.linprog(method='highs')``.

    Returns ``(x, duals, reduced_costs)`` in the instance's variable / row order,
    or ``None`` if the LP is infeasible, unbounded, hits `time_limit` (seconds),
    or the solver fails for any reason (the caller decides what to do and
    charges the call under ``lp``).

    Sign convention: ``duals[j]`` is the sensitivity ``d obj* / d b_j`` of the
    optimal objective to the ORIGINAL right-hand side (``<= 0`` for ``LE`` rows,
    ``>= 0`` for ``GE`` rows, free for ``EQ`` rows), and ``reduced_costs = c - A^T y``
    clipped to ``[-1e6, 1e6]``, so at an optimal basis a variable at its lower
    bound has reduced cost ``>= 0``, one at its upper bound ``<= 0``, a basic one 0.
    """
    try:
        from scipy.optimize import linprog
    except ImportError:            # pragma: no cover - scipy is a hard dependency
        return None
    A: sp.csr_matrix = inst.A
    m, n = A.shape
    le = np.flatnonzero(inst.sense == LE)
    ge = np.flatnonzero(inst.sense == GE)
    eq = np.flatnonzero(inst.sense == EQ)
    A_ub = b_ub = A_eq = b_eq = None
    if le.size or ge.size:
        A_ub = sp.vstack([A[le], -A[ge]], format="csr")
        b_ub = np.concatenate([inst.b[le], -inst.b[ge]])
    if eq.size:
        A_eq = A[eq]
        b_eq = inst.b[eq]
    bounds = [(None if not np.isfinite(lo) else float(lo), None if not np.isfinite(hi) else float(hi))
              for lo, hi in zip(inst.lb, inst.ub)]
    options: dict[str, Any] = {}
    if time_limit is not None:
        options["time_limit"] = float(time_limit)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            res = linprog(inst.c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq, bounds=bounds,
                          method="highs", options=options)
    except Exception:               # solver failure of any kind: let the caller decide
        return None
    if res is None or int(res.status) != 0 or res.x is None:
        return None
    x = np.asarray(res.x, dtype=np.float64).reshape(n)
    duals = np.zeros(m, dtype=np.float64)
    if le.size or ge.size:
        marg = np.asarray(res.ineqlin.marginals, dtype=np.float64).reshape(le.size + ge.size)
        duals[le] = marg[:le.size]
        duals[ge] = -marg[le.size:]            # the GE row was negated: d obj / d b_j = -d obj / d(-b_j)
    if eq.size:
        duals[eq] = np.asarray(res.eqlin.marginals, dtype=np.float64).reshape(eq.size)
    reduced = inst.c - np.asarray(A.T @ duals).ravel()
    if not (np.all(np.isfinite(x)) and np.all(np.isfinite(duals)) and np.all(np.isfinite(reduced))):
        return None
    return x, duals, np.clip(reduced, -BOUND_CLIP, BOUND_CLIP)


# ---------------------------------------------------------------------------
# helpers shared by both paths
# ---------------------------------------------------------------------------
def encode_solution(static: StaticFeatures, x: np.ndarray, atol: float = 1e-6) -> np.ndarray:
    """Vectorised ``TokenSpec.encode``: clean solution -> candidate position per token (int64).

    Guarantees: identical to ``static.tokens.encode(x, atol)`` on every representable
    `x`. Raises ``ValueError`` if some token has no matching candidate, a VAR token
    matches several (impossible for a proper domain) or a GROUP token does not
    select exactly one alternative.
    """
    tk = static.tokens
    x = np.asarray(x, dtype=np.float64).reshape(static.n)
    T = static.n_tokens
    if T == 0:
        return np.zeros(0, dtype=np.int64)
    is_var = tk.kind[static.cand_tok] == VAR_TOKEN
    xv = x[static.cand_var]
    hit = np.where(is_var, np.abs(tk.cand_values - xv) <= atol, np.abs(xv - 1.0) <= atol)
    n_hit = np.bincount(static.cand_tok[hit], minlength=T)
    if np.any(n_hit != 1):
        bad = np.flatnonzero(n_hit != 1)[:5].tolist()
        raise ValueError(f"solution not representable: tokens {bad} have {n_hit[bad].tolist()} matching candidates")
    grp = tk.kind == GROUP_TOKEN
    if grp.any():
        mass = np.bincount(static.cand_tok, weights=np.abs(xv), minlength=T)
        if np.any(np.abs(mass[grp] - 1.0) > atol * static.tok_sizes[grp]):
            raise ValueError("group token: alternatives other than the selected one are not zero")
    flat = np.flatnonzero(hit)
    return (flat - static.tok_offsets[static.cand_tok[flat]]).astype(np.int64)


def row_activity_bounds(static: StaticFeatures, lb_work: np.ndarray, ub_work: np.ndarray
                        ) -> dict[str, np.ndarray]:
    """Signed row activity bounds under working bounds, recomputed from scratch (vectorised csr).

    Returns ``minact_fin`` / ``maxact_fin`` (finite parts of the minimal / maximal
    activity), ``min_inf`` / ``max_inf`` (bool, an infinite contribution exists),
    ``fixed_contrib`` (sum of ``a_ji x_i`` over fixed variables) and ``n_fixed``
    (fixed variables per row).  ``a * inf`` with ``a == 0`` counts as 0.
    """
    a, rows, cols, m = static._a, static.edge_con, static.edge_var, static.m
    lo, hi = lb_work[cols], ub_work[cols]
    pos = a > 0
    with np.errstate(invalid="ignore"):
        minc = np.where(pos, a * lo, a * hi)
        maxc = np.where(pos, a * hi, a * lo)
    zero = a == 0
    minc[zero] = 0.0
    maxc[zero] = 0.0
    fin_min, fin_max = np.isfinite(minc), np.isfinite(maxc)
    minact = np.bincount(rows, weights=np.where(fin_min, minc, 0.0), minlength=m)
    maxact = np.bincount(rows, weights=np.where(fin_max, maxc, 0.0), minlength=m)
    min_inf = np.bincount(rows[~fin_min], minlength=m) > 0
    max_inf = np.bincount(rows[~fin_max], minlength=m) > 0
    fixed = (lb_work == ub_work) & np.isfinite(lb_work)
    fixed_e = fixed[cols]
    fixed_contrib = np.bincount(rows, weights=np.where(fixed_e, a * np.where(fixed_e, lo, 0.0), 0.0), minlength=m)
    n_fixed = np.bincount(rows[fixed_e], minlength=m).astype(np.int64)
    return {"minact_fin": minact, "maxact_fin": maxact, "min_inf": min_inf, "max_inf": max_inf,
            "fixed_contrib": fixed_contrib, "n_fixed": n_fixed}


def _dynamic_row_block(static: StaticFeatures, lb_work: np.ndarray, ub_work: np.ndarray) -> np.ndarray:
    """(m, len(_CON_DYNAMIC)) float64 dynamic row features from the working bounds."""
    inst = static.inst
    act = row_activity_bounds(static, lb_work, ub_work)
    rs, b = static.row_scale, inst.b
    minact = np.where(act["min_inf"], -np.inf, act["minact_fin"])
    maxact = np.where(act["max_inf"], np.inf, act["maxact_fin"])
    with np.errstate(invalid="ignore"):
        slack_min = _clip_feat(np.where(act["min_inf"], FEATURE_CLIP, (b - act["minact_fin"]) / rs))
        slack_max = _clip_feat(np.where(act["max_inf"], FEATURE_CLIP, (act["maxact_fin"] - b) / rs))
    tol = _ATOL + 1e-9 * np.abs(b)
    le, ge, eq = inst.sense == LE, inst.sense == GE, inst.sense == EQ
    sat_le = maxact <= b + tol
    sat_ge = minact >= b - tol
    satisfied = (le & sat_le) | (ge & sat_ge) | (eq & sat_le & sat_ge)
    deg = np.maximum(static._con_deg, 1)
    return np.stack([
        _clip_feat(act["fixed_contrib"] / rs), slack_min, slack_max,
        act["min_inf"].astype(np.float64), act["max_inf"].astype(np.float64),
        act["n_fixed"] / deg, satisfied.astype(np.float64)], axis=1)


def _propagated_training_state(static: StaticFeatures, tok_mask: np.ndarray,
                               tok_clean: np.ndarray, dual_fixing: bool = False) -> PartialState:
    """PartialState with the visible tokens fixed as decisions and propagated to a fixpoint.

    ``dual_fixing`` builds the propagator with dual fixing (``Propagator(inst, dual_fixing=True)``).
    Off, the propagator is sound.
    Raises ``ValueError`` if propagation prunes the state: the visible part of a
    verified solution can never be contradictory, and dual fixing never prunes a
    state that has a feasible completion (the clean solution is one), so that is a
    data or propagator bug in both modes.
    """
    state = PartialState(static.inst, static.tokens)
    for t in np.flatnonzero(~tok_mask):
        state.fix(int(t), int(tok_clean[t]), True, {"decision": int(t)})
    prop = Propagator(static.inst, dual_fixing=True) if dual_fixing else Propagator(static.inst)
    ev = prop.propagate(state)
    if ev.status == "PRUNE":
        raise ValueError(f"propagation pruned the visible part of a clean solution ({ev.reason}); "
                         "the solution or the propagator is wrong")
    return state


def _flat_admissible(state: PartialState, static: StaticFeatures) -> np.ndarray:
    """Concatenated ``state.admissible(t)`` over all tokens (bool, (N_cand,))."""
    T = static.n_tokens
    if T == 0:
        return np.zeros(0, dtype=bool)
    return np.concatenate([np.asarray(state.admissible(t), dtype=bool) for t in range(T)])


# ---------------------------------------------------------------------------
# graph dict
# ---------------------------------------------------------------------------
def build_graph_dict(static: StaticFeatures, state: PartialState | None = None, *,
                     tok_mask: np.ndarray | None = None, x_visible: np.ndarray | None = None,
                     target: np.ndarray | None = None, loss_weight: np.ndarray | None = None,
                     cfg: FeatureConfig | None = None) -> dict[str, np.ndarray]:
    """Single-graph dict (numpy, un-offset) for :meth:`GraphBatch.from_numpy` / ``collate``.

    Inference path (`state` given): ``tok_masked = state.fixed < 0``,
    ``cand_admissible`` from ``state.admissible(t)``, visible values from
    ``state.partial_vector()``, decision flags from ``state.decision`` and the
    dynamic row block from ``state.lb_work / ub_work``. `tok_mask` / `x_visible`
    are ignored.  Training path (`state is None`): `tok_mask` (bool per token,
    True = MASK) and `x_visible` (the clean solution, shape ``(n,)``) are
    required. Visible tokens are admissible exactly at their clean candidate,
    masked tokens fully admissible unless ``cfg.propagate_training_states``.
    `target` defaults to :func:`encode_solution` of `x_visible` and
    `loss_weight` is passed through (``None`` -> zeros in the batch).

    `cfg` defaults to ``static.cfg``. A `cfg` whose ``lp_features`` differs from
    the static one raises ``ValueError`` (the static block was built for it).
    Guarantees: all widths equal :func:`feature_widths`. Every float feature is
    finite with magnitude ``<= FEATURE_CLIP``. No clean value of a masked token
    influences any feature. deterministic.

    Propagated training states (``cfg.propagate_training_states``): the visible
    tokens are fixed as decisions and propagated (with dual fixing iff
    ``cfg.train_state_dual_fixing``). Admissibility, decision flags and working
    bounds come from the propagated state.  How the LOSS treats a masked token the
    propagator narrowed: :meth:`Denoiser.masked_nll` sums ``loss_weight * -log
    p(target)`` over masked tokens, and inadmissible candidates have logit -inf,
    so a token fixed at its label value contributes exactly 0 (a singleton
    softmax) and a token whose label value was ruled out would contribute +inf
    (``masked_nll`` raises).  Sound propagation never rules out the label value
    (every feasible completion, the label included, respects it): that raises
    ``ValueError`` here, like a PRUNE.  Dual fixing can: it fixes a token at its
    cheaper bound once no row needs it, e.g. a redundant set-cover column of the
    label.  Such a CONFLICT token is always fixed (a dual fixing fixes, and the
    later sound implications hold for the label with the dual fixings
    substituted, x*), and its target is set to the fixed value: the effective label
    is x*, which the dual-fixing guarantee makes feasible and no more expensive,
    which agrees with the label on every visible and every other masked token, and
    whose conflict terms are exactly 0 like any other fixed token -- the same loss
    as dropping them, with a target that stays a feasible completion of the state.
    ``cfg.train_state_implied_visible`` additionally presents every masked token
    the propagator fixed as the controller does at inference (visible at its fixed
    value -- x*'s value --, as an implication, loss weight 0, out of ``tok_masked``
    and the mask fraction). Without it such tokens stay masked with one admissible
    candidate.  The objective
    (targets, weights, the zero terms of implied tokens) is the same either way. Only
    the inputs, hence the predictions, differ.
    """
    cfg = static.cfg if cfg is None else cfg
    if cfg.lp_features != static.cfg.lp_features:
        raise ValueError("cfg.lp_features differs from the configuration the static features were built with")
    inst, tk = static.inst, static.tokens
    n, m, T = static.n, static.m, static.n_tokens
    var_token = tk.var_token
    is_tok = static.is_token
    t_of = var_token[is_tok]

    if state is not None:
        if state.n_tokens != T or state.inst.n != n:
            raise ValueError("state does not belong to this instance")
        tok_masked = np.asarray(state.fixed < 0, dtype=bool)
        decision = np.asarray(state.decision, dtype=bool)
        cand_adm = _flat_admissible(state, static)
        x_vis, _ = state.partial_vector()
        lb_work, ub_work = np.asarray(state.lb_work, dtype=np.float64), np.asarray(state.ub_work, dtype=np.float64)
        mask_fraction = float(state.mask_fraction())
        tgt = None if target is None else np.asarray(target, dtype=np.int64).reshape(T)
    else:
        if tok_mask is None or x_visible is None:
            raise ValueError("the training path needs tok_mask and x_visible (or pass a PartialState)")
        tok_masked = np.asarray(tok_mask, dtype=bool).reshape(T)
        x_vis = np.asarray(x_visible, dtype=np.float64).reshape(n)
        tok_clean = encode_solution(static, x_vis) if target is None else np.asarray(target, dtype=np.int64).reshape(T)
        tgt = tok_clean
        pstate = (_propagated_training_state(static, tok_masked, tok_clean, cfg.train_state_dual_fixing)
                  if cfg.propagate_training_states else None)
        if pstate is not None:
            cand_adm = _flat_admissible(pstate, static)
            decision = np.asarray(pstate.decision, dtype=bool)
            lb_work, ub_work = pstate.lb_work.astype(np.float64), pstate.ub_work.astype(np.float64)
            fixed = np.asarray(pstate.fixed, dtype=np.int64)
            # masked tokens whose label candidate the propagator ruled out (docstring, "Propagated
            # training states"): impossible for sound propagation, allowed only for dual-fixed tokens
            # when dual fixing is on
            conflict = tok_masked & ~cand_adm[static.tok_offsets[:-1] + tok_clean]
            if conflict.any():
                ct = np.flatnonzero(conflict)
                # every conflict must be a dual fixing itself (a fixed VAR token whose bound reason is one)
                not_df = [int(t) for t in ct
                          if fixed[t] < 0 or tk.kind[t] != VAR_TOKEN
                          or not any(r and "dual_fix" in r for r in (pstate.reason_lb[int(tk.var[t])],
                                                                      pstate.reason_ub[int(tk.var[t])]))]
                if not cfg.train_state_dual_fixing or not_df:
                    raise ValueError(f"propagation ruled out the clean value of masked token(s) "
                                     f"{(not_df or ct.tolist())[:5]} by a sound implication; "
                                     "the solution or the propagator is wrong")
                # effective label x* = the label with the dual fixings substituted (feasible, no worse)
                tgt = tok_clean.copy()
                tgt[conflict] = fixed[conflict]
                x_vis = x_vis.copy()
                for t in np.flatnonzero(conflict):
                    tk.apply(x_vis, int(t), int(fixed[t]))
            if cfg.train_state_implied_visible:
                implied = tok_masked & (fixed >= 0)
                if implied.any():
                    # shown as the controller shows an implication: visible, at its fixed value
                    tok_masked = tok_masked & ~implied
                    if loss_weight is not None:
                        loss_weight = np.where(implied, 0.0, np.asarray(loss_weight, dtype=np.float64).reshape(T))
        else:
            # visible tokens: admissible exactly at the clean candidate (as a PartialState fixing would
            # record it). Masked tokens: every candidate (nothing has been proved impossible)
            cand_adm = np.ones(static.cand_tok.size, dtype=bool)
            vis_c = ~tok_masked[static.cand_tok]
            pos = np.arange(static.cand_tok.size) - static.tok_offsets[static.cand_tok]
            cand_adm[vis_c] = pos[vis_c] == tok_clean[static.cand_tok[vis_c]]
            decision = ~tok_masked
            lb_work = np.array(static.var_lo, copy=True)
            ub_work = np.array(static.var_hi, copy=True)
            lb_work[~is_tok], ub_work[~is_tok] = inst.lb[~is_tok], inst.ub[~is_tok]
            vis_vars = np.flatnonzero(is_tok)[~tok_masked[t_of]]
            lb_work[vis_vars] = ub_work[vis_vars] = x_vis[vis_vars]
        mask_fraction = float(tok_masked.mean()) if T else 0.0

    # -- dynamic variable block -------------------------------------------------------
    n_adm = np.bincount(static.cand_tok[cand_adm], minlength=T).astype(np.float64)
    adm_frac_tok = n_adm / np.maximum(static.tok_sizes, 1)
    is_masked = np.zeros(n, dtype=np.float64)
    visible = np.zeros(n, dtype=np.float64)
    adm_frac = np.zeros(n, dtype=np.float64)
    is_decision = np.zeros(n, dtype=np.float64)
    if t_of.size:
        masked_v = tok_masked[t_of]
        is_masked[is_tok] = masked_v
        span = static.var_hi[is_tok] - static.var_lo[is_tok]
        scaled = np.where(span > 0, (x_vis[is_tok] - static.var_lo[is_tok]) / np.where(span > 0, span, 1.0), 0.5)
        visible[is_tok] = np.where(masked_v, 0.0, np.clip(scaled, 0.0, 1.0))
        adm_frac[is_tok] = adm_frac_tok[t_of]
        is_decision[is_tok] = decision[t_of]
    var_dyn = np.stack([is_masked, visible, adm_frac, is_decision], axis=1).astype(np.float32)   # (n, 4)
    var_feat = np.concatenate([static.var_static, var_dyn], axis=1)

    # -- dynamic row block ---------------------------------------------------------------
    if cfg.dynamic_row_features:
        con_dyn = _dynamic_row_block(static, lb_work, ub_work).astype(np.float32)               # (m, 7)
        con_feat = np.concatenate([static.con_static, con_dyn], axis=1)
    else:
        con_feat = static.con_static

    graph: dict[str, np.ndarray] = {
        "var_feat": var_feat, "con_feat": con_feat,
        "edge_var": static.edge_var, "edge_con": static.edge_con, "edge_feat": static.edge_feat,
        "tok_kind": static.tok_kind, "tok_masked": tok_masked,
        "cand_tok": static.cand_tok, "cand_var": static.cand_var, "cand_feat": static.cand_feat_static,
        "cand_admissible": cand_adm,
        "global_feat": np.array([mask_fraction, np.log1p(n) / 10.0, np.log1p(m) / 10.0], dtype=np.float32),
    }
    if tgt is not None:
        graph["target"] = tgt
    if loss_weight is not None:
        graph["loss_weight"] = np.asarray(loss_weight, dtype=np.float32).reshape(T)
    return graph
