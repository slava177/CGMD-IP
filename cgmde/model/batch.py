"""GraphBatch: the only tensor layout the model sees.

A batch is a disjoint union of bipartite variable-row graphs plus the token /
candidate structure the denoiser scores.  Ragged structures are flattened with
index arrays. All tensors live on one device.

Single-graph dict
-----------------
:meth:`GraphBatch.from_numpy` and :meth:`GraphBatch.collate` consume plain dicts
of numpy arrays whose keys are the tensor names below with UN-OFFSET indices
(every index refers to that graph alone).  Required keys::

    var_feat        (N_var, F_var)  float     per-variable static + dynamic features
    con_feat        (N_con, F_con)  float     per-row features
    edge_var        (E,)            int       variable end of each nonzero
    edge_con        (E,)            int       row end of each nonzero
    edge_feat       (E, F_edge)     float
    tok_kind        (N_tok,)        int       0 = VAR_TOKEN, 1 = GROUP_TOKEN
    tok_masked      (N_tok,)        bool      True = MASK (the denoiser predicts these)
    cand_tok        (N_cand,)       int       token of each candidate. Candidates of a
                                              token are contiguous and tokens appear in
                                              increasing order (0,0,0,1,1,2,...)
    cand_var        (N_cand,)       int       variable whose embedding scores the candidate
                                              (VAR token: its variable repeated, GROUP
                                              token: the alternative's variable)
    cand_feat       (N_cand, F_cand) float    VAR tokens: value features. GROUP tokens: zeros
    cand_admissible (N_cand,)       bool      False = proved impossible (logit forced to -inf)

Optional keys (defaults in brackets)::

    target          (N_tok,)        int       position of the clean candidate within the
                                              token, -1 when unknown            [-1]
    loss_weight     (N_tok,)        float     K*r_k/n for masked tokens, else 0  [0]
    global_feat     (F_global,) or (1, F_global) float                          [width 0]

``var_batch``, ``con_batch``, ``tok_batch`` and ``n_graphs`` are DERIVED by the
constructors and must not be given.  Feature widths are read from the arrays,
never hard-coded.
"""
from __future__ import annotations

from dataclasses import dataclass, fields, replace
from typing import Any, Mapping, Sequence

import numpy as np
import torch

VAR_TOKEN, GROUP_TOKEN = 0, 1          # same encoding as cgmde.instance

_REQUIRED_KEYS = ("var_feat", "con_feat", "edge_var", "edge_con", "edge_feat", "tok_kind",
                  "tok_masked", "cand_tok", "cand_var", "cand_feat", "cand_admissible")
_DERIVED_KEYS = ("var_batch", "con_batch", "tok_batch", "n_graphs")


# ---------------------------------------------------------------------------
# segment reductions
# ---------------------------------------------------------------------------
def _expand_index(segment_ids: torch.Tensor, values: torch.Tensor) -> torch.Tensor:
    """Broadcast a (N,) index to the shape of `values` (N, ...) for scatter ops."""
    if values.dim() == 1:
        return segment_ids
    view = segment_ids.view(-1, *([1] * (values.dim() - 1)))
    return view.expand_as(values)


def segment_sum(values: torch.Tensor, segment_ids: torch.Tensor, n_segments: int) -> torch.Tensor:
    """Sum of `values` (N, ...) per segment -> (n_segments, ...).

    Guarantees: empty segments are exactly 0. Differentiable w.r.t. `values`.
    """
    out = values.new_zeros((int(n_segments),) + tuple(values.shape[1:]))
    return out.index_add(0, segment_ids, values)


def segment_max(values: torch.Tensor, segment_ids: torch.Tensor, n_segments: int) -> torch.Tensor:
    """Maximum of `values` (N, ...) per segment -> (n_segments, ...).

    Guarantees: empty segments are exactly -inf (as are segments whose entries
    are all -inf). Never NaN for non-NaN inputs.  Differentiable (gradient goes
    to the arg-max entries).
    """
    out = values.new_full((int(n_segments),) + tuple(values.shape[1:]), float("-inf"))
    return out.scatter_reduce(0, _expand_index(segment_ids, values), values, reduce="amax",
                              include_self=True)


def segment_logsumexp(values: torch.Tensor, segment_ids: torch.Tensor, n_segments: int) -> torch.Tensor:
    """Numerically stable log-sum-exp of `values` (N, ...) per segment -> (n_segments, ...).

    Guarantees: -inf-safe.  A segment that is empty or whose entries are all
    -inf gets exactly -inf (never NaN), and entries equal to -inf receive zero
    gradient.  For segments with at least one finite entry the value equals
    ``torch.logsumexp`` over that segment and the gradient is the segment
    softmax.  The per-segment shift is detached, which is exact because
    ``m + log(sum(exp(x - m)))`` does not depend on ``m``.
    """
    m = segment_max(values.detach(), segment_ids, n_segments)
    m_safe = torch.where(torch.isfinite(m), m, torch.zeros_like(m))
    shifted = values - m_safe[segment_ids]                    # -inf entries stay -inf
    s = segment_sum(torch.exp(shifted), segment_ids, n_segments)
    has_mass = s > 0
    s_safe = torch.where(has_mass, s, torch.ones_like(s))
    out = m_safe + torch.log(s_safe)
    return torch.where(has_mass, out, torch.full_like(out, float("-inf")))


# ---------------------------------------------------------------------------
# GraphBatch
# ---------------------------------------------------------------------------

def _reshape_rows(a: np.ndarray, n_rows: int) -> np.ndarray:
    """Reshape a feature array to (n_rows, F), tolerating n_rows == 0.

    numpy cannot infer F from an empty array with reshape(0, -1). When the input is
    already 2-D its trailing dimension is kept, otherwise F = 1.
    """
    if n_rows == 0:
        f = a.shape[-1] if a.ndim == 2 else (a.shape[0] if a.ndim == 1 and a.size > 0 else 1)
        return np.zeros((0, f), dtype=a.dtype)
    return a.reshape(n_rows, -1)

@dataclass
class GraphBatch:
    """A collated batch of `n_graphs` bipartite graphs with token/candidate structure.

    The field layout below is the contract between features and model.  Instances
    built by :meth:`from_numpy` / :meth:`collate` satisfy :meth:`validate`.
    The model relies on ``cand_tok`` being sorted with contiguous tokens.
    """
    var_feat: torch.Tensor          # (N_var, F_var) float32
    con_feat: torch.Tensor          # (N_con, F_con) float32
    edge_var: torch.Tensor          # (E,) long
    edge_con: torch.Tensor          # (E,) long
    edge_feat: torch.Tensor         # (E, F_edge) float32
    var_batch: torch.Tensor         # (N_var,) long
    con_batch: torch.Tensor         # (N_con,) long
    n_graphs: int
    tok_kind: torch.Tensor          # (N_tok,) int8
    tok_batch: torch.Tensor         # (N_tok,) long
    tok_masked: torch.Tensor        # (N_tok,) bool
    cand_tok: torch.Tensor          # (N_cand,) long, sorted, contiguous per token
    cand_var: torch.Tensor          # (N_cand,) long
    cand_feat: torch.Tensor         # (N_cand, F_cand) float32
    cand_admissible: torch.Tensor   # (N_cand,) bool
    target: torch.Tensor            # (N_tok,) long, -1 = unknown
    loss_weight: torch.Tensor       # (N_tok,) float32
    global_feat: torch.Tensor       # (n_graphs, F_global) float32

    # -- widths and sizes ---------------------------------------------------
    @property
    def F_var(self) -> int:
        return int(self.var_feat.shape[1])

    @property
    def F_con(self) -> int:
        return int(self.con_feat.shape[1])

    @property
    def F_edge(self) -> int:
        return int(self.edge_feat.shape[1])

    @property
    def F_cand(self) -> int:
        return int(self.cand_feat.shape[1])

    @property
    def F_global(self) -> int:
        return int(self.global_feat.shape[1])

    @property
    def N_var(self) -> int:
        return int(self.var_feat.shape[0])

    @property
    def N_con(self) -> int:
        return int(self.con_feat.shape[0])

    @property
    def E(self) -> int:
        return int(self.edge_var.shape[0])

    @property
    def N_tok(self) -> int:
        return int(self.tok_kind.shape[0])

    @property
    def N_cand(self) -> int:
        return int(self.cand_tok.shape[0])

    @property
    def device(self) -> torch.device:
        return self.var_feat.device

    # -- token bookkeeping ---------------------------------------------------
    def token_counts(self) -> torch.Tensor:
        """(N_tok,) long: number of candidates of each token (0 allowed)."""
        return torch.bincount(self.cand_tok, minlength=self.N_tok)

    def token_offsets(self) -> torch.Tensor:
        """(N_tok,) long: flat index of each token's first candidate (requires sorted `cand_tok`).

        Position `a` of token `t` is the flat candidate ``token_offsets()[t] + a``.
        """
        counts = self.token_counts()
        return torch.cumsum(counts, 0) - counts

    # -- construction --------------------------------------------------------
    @staticmethod
    def from_numpy(graph: Mapping[str, Any], device: torch.device | str = "cpu") -> "GraphBatch":
        """Build a one-graph batch from a single-graph dict (module docstring for the keys).

        Guarantees: dtypes as in the contract, ``n_graphs == 1``, all ``*_batch``
        arrays zero, optional keys defaulted, and :meth:`validate` passes (else
        ``ValueError``).
        """
        return GraphBatch.collate([graph], device)

    @staticmethod
    def collate(graphs: Sequence[Mapping[str, Any]], device: torch.device | str = "cpu") -> "GraphBatch":
        """Concatenate single-graph dicts into one batch, offsetting every index array.

        Guarantees: graph `g`'s variables / rows / tokens / candidates occupy
        contiguous ranges in graph order, so ``cand_tok`` stays sorted.
        ``edge_var``, ``cand_var`` are offset by the variable count, ``edge_con``
        by the row count and ``cand_tok`` by the token count of the preceding
        graphs. ``*_batch`` give the graph id.  ``global_feat`` must be present in
        all graphs or in none (width 0). A mixture raises ``ValueError``.
        :meth:`validate` passes on the result.
        """
        if len(graphs) == 0:
            raise ValueError("collate needs at least one graph")
        device = torch.device(device)
        for g_idx, g in enumerate(graphs):
            missing = [k for k in _REQUIRED_KEYS if k not in g]
            if missing:
                raise ValueError(f"graph {g_idx}: missing keys {missing}")
            bad = [k for k in _DERIVED_KEYS if k in g]
            if bad:
                raise ValueError(f"graph {g_idx}: keys {bad} are derived by collate and must not be given")
        has_global = [("global_feat" in g and g["global_feat"] is not None) for g in graphs]
        if any(has_global) and not all(has_global):
            raise ValueError("global_feat must be present in all graphs or in none")

        cols: dict[str, list[np.ndarray]] = {k: [] for k in _REQUIRED_KEYS + ("target", "loss_weight",
                                                                                  "var_batch", "con_batch",
                                                                                  "tok_batch")}
        glob: list[np.ndarray] = []
        off_var = off_con = off_tok = 0
        for g_idx, g in enumerate(graphs):
            var_feat = np.asarray(g["var_feat"], dtype=np.float32)
            con_feat = np.asarray(g["con_feat"], dtype=np.float32)
            if var_feat.ndim != 2 or con_feat.ndim != 2:
                raise ValueError(f"graph {g_idx}: var_feat/con_feat must be 2-D")
            n_var, n_con = var_feat.shape[0], con_feat.shape[0]
            tok_kind = np.asarray(g["tok_kind"], dtype=np.int8).reshape(-1)
            n_tok = tok_kind.shape[0]
            cand_tok = np.asarray(g["cand_tok"], dtype=np.int64).reshape(-1)
            n_cand = cand_tok.shape[0]

            cols["var_feat"].append(var_feat)
            cols["con_feat"].append(con_feat)
            cols["edge_var"].append(np.asarray(g["edge_var"], dtype=np.int64).reshape(-1) + off_var)
            cols["edge_con"].append(np.asarray(g["edge_con"], dtype=np.int64).reshape(-1) + off_con)
            cols["edge_feat"].append(_reshape_rows(np.asarray(g["edge_feat"], dtype=np.float32),
                                                   cols["edge_var"][-1].shape[0]))
            cols["tok_kind"].append(tok_kind)
            cols["tok_masked"].append(np.asarray(g["tok_masked"], dtype=bool).reshape(-1))
            cols["cand_tok"].append(cand_tok + off_tok)
            cols["cand_var"].append(np.asarray(g["cand_var"], dtype=np.int64).reshape(-1) + off_var)
            cols["cand_feat"].append(_reshape_rows(np.asarray(g["cand_feat"], dtype=np.float32), n_cand))
            cols["cand_admissible"].append(np.asarray(g["cand_admissible"], dtype=bool).reshape(-1))
            tgt = g.get("target")
            cols["target"].append(np.full(n_tok, -1, dtype=np.int64) if tgt is None
                                  else np.asarray(tgt, dtype=np.int64).reshape(-1))
            lw = g.get("loss_weight")
            cols["loss_weight"].append(np.zeros(n_tok, dtype=np.float32) if lw is None
                                       else np.asarray(lw, dtype=np.float32).reshape(-1))
            cols["var_batch"].append(np.full(n_var, g_idx, dtype=np.int64))
            cols["con_batch"].append(np.full(n_con, g_idx, dtype=np.int64))
            cols["tok_batch"].append(np.full(n_tok, g_idx, dtype=np.int64))
            if has_global[g_idx]:
                glob.append(np.asarray(g["global_feat"], dtype=np.float32).reshape(1, -1))
            off_var += n_var
            off_con += n_con
            off_tok += n_tok

        def cat(name: str, dtype: torch.dtype) -> torch.Tensor:
            arr = np.concatenate(cols[name], axis=0)
            return torch.as_tensor(arr).to(device=device, dtype=dtype)

        if glob:
            global_feat = torch.as_tensor(np.concatenate(glob, axis=0)).to(device=device, dtype=torch.float32)
        else:
            global_feat = torch.zeros((len(graphs), 0), dtype=torch.float32, device=device)

        batch = GraphBatch(
            var_feat=cat("var_feat", torch.float32), con_feat=cat("con_feat", torch.float32),
            edge_var=cat("edge_var", torch.long), edge_con=cat("edge_con", torch.long),
            edge_feat=cat("edge_feat", torch.float32),
            var_batch=cat("var_batch", torch.long), con_batch=cat("con_batch", torch.long),
            n_graphs=len(graphs),
            tok_kind=cat("tok_kind", torch.int8), tok_batch=cat("tok_batch", torch.long),
            tok_masked=cat("tok_masked", torch.bool),
            cand_tok=cat("cand_tok", torch.long), cand_var=cat("cand_var", torch.long),
            cand_feat=cat("cand_feat", torch.float32), cand_admissible=cat("cand_admissible", torch.bool),
            target=cat("target", torch.long), loss_weight=cat("loss_weight", torch.float32),
            global_feat=global_feat,
        )
        batch.validate()
        return batch

    # -- utilities -----------------------------------------------------------
    def to(self, device: torch.device | str) -> "GraphBatch":
        """Return a copy with every tensor on `device` (same object if already there)."""
        device = torch.device(device)
        if self.device == device:
            return self
        moved = {f.name: (getattr(self, f.name).to(device) if isinstance(getattr(self, f.name), torch.Tensor)
                          else getattr(self, f.name)) for f in fields(self)}
        return replace(self, **moved)

    def validate(self) -> None:
        """Raise ``ValueError`` if shapes, dtypes, index ranges or token layout break the contract.

        Checks: 2-D feature tensors with matching first dimensions. Index arrays
        within range. ``cand_tok`` non-decreasing (contiguous tokens in order).
        ``target < n_candidates`` for every token with a target. Every candidate's
        variable belongs to the same graph as its token. ``global_feat`` has
        ``n_graphs`` rows.
        """
        def n(x: torch.Tensor) -> int:
            return int(x.shape[0])

        N_var, N_con, E, N_tok, N_cand = self.N_var, self.N_con, self.E, self.N_tok, self.N_cand
        if self.var_feat.dim() != 2 or self.con_feat.dim() != 2 or self.edge_feat.dim() != 2 or self.cand_feat.dim() != 2:
            raise ValueError("var_feat, con_feat, edge_feat, cand_feat must be 2-D")
        if n(self.edge_con) != E or n(self.edge_feat) != E:
            raise ValueError("edge_var, edge_con, edge_feat must have the same length")
        if n(self.var_batch) != N_var or n(self.con_batch) != N_con:
            raise ValueError("var_batch / con_batch length mismatch")
        for name in ("tok_batch", "tok_masked", "target", "loss_weight"):
            if n(getattr(self, name)) != N_tok:
                raise ValueError(f"{name} must have length N_tok={N_tok}")
        for name in ("cand_var", "cand_feat", "cand_admissible"):
            if n(getattr(self, name)) != N_cand:
                raise ValueError(f"{name} must have length N_cand={N_cand}")
        if self.global_feat.dim() != 2 or n(self.global_feat) != self.n_graphs:
            raise ValueError("global_feat must be (n_graphs, F_global)")
        if E and (int(self.edge_var.min()) < 0 or int(self.edge_var.max()) >= N_var):
            raise ValueError("edge_var out of range")
        if E and (int(self.edge_con.min()) < 0 or int(self.edge_con.max()) >= N_con):
            raise ValueError("edge_con out of range")
        if N_cand:
            if int(self.cand_tok.min()) < 0 or int(self.cand_tok.max()) >= N_tok:
                raise ValueError("cand_tok out of range")
            if int(self.cand_var.min()) < 0 or int(self.cand_var.max()) >= N_var:
                raise ValueError("cand_var out of range")
            if N_cand > 1 and bool((self.cand_tok[1:] < self.cand_tok[:-1]).any()):
                raise ValueError("cand_tok must be non-decreasing (candidates of a token contiguous, tokens in order)")
            if bool((self.var_batch[self.cand_var] != self.tok_batch[self.cand_tok]).any()):
                raise ValueError("a candidate's variable and its token belong to different graphs")
        if N_tok:
            counts = self.token_counts()
            has_t = self.target >= 0
            if bool((self.target[has_t] >= counts[has_t]).any()):
                raise ValueError("target position >= number of candidates of the token")
            if int(self.tok_batch.max()) >= self.n_graphs or int(self.var_batch.max() if N_var else -1) >= self.n_graphs:
                raise ValueError("*_batch ids must be < n_graphs")

    def __repr__(self) -> str:                                  # short, one line
        return (f"GraphBatch(n_graphs={self.n_graphs}, N_var={self.N_var}, N_con={self.N_con}, E={self.E}, "
                f"N_tok={self.N_tok}, N_cand={self.N_cand}, F_var={self.F_var}, F_con={self.F_con}, "
                f"F_edge={self.F_edge}, F_cand={self.F_cand}, F_global={self.F_global}, device={self.device})")


__all__ = ["GraphBatch", "VAR_TOKEN", "GROUP_TOKEN", "segment_sum", "segment_max", "segment_logsumexp"]
