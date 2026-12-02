"""Bipartite message-passing encoders in the style of Gasse et al. (2019).

Variables and rows are embedded by input MLPs. `layers` rounds of two
half-convolutions (variables -> rows, then rows -> variables) follow.  Each
half-convolution computes a message MLP on ``[h_src, h_dst, edge_feat]`` per
nonzero, aggregates by degree-normalised mean into the destination node, applies
an update MLP on ``[h_dst, aggregate]`` with a residual connection and LayerNorm.

The encoder is permutation-equivariant over variables and over rows, uses no
node identifiers, and by default receives no time / mask-fraction input: the
optional global feature broadcast is off unless `use_global=True`.  No environment-variable toggles: all widths are
explicit constructor arguments and are stored in the denoiser checkpoint.

:class:`GatedBipartiteEncoder` (``DenoiserConfig.encoder = "gated"``) is the edge-gated residual
encoder on the same bipartite graph, with the same constructor conventions and the same forward signature and
output: an edge state per nonzero, a sigmoid gate on ``[h_src, h_dst, edge state]`` multiplying the
messages of every half-convolution, the gated messages aggregated by sum AND mean (degree-aware),
the residual + LayerNorm update of the residual gated graph convnets (Bresson & Laurent 2017), the
edge state updated once per round, and the rounds optionally cycling through fewer weight sets than
rounds (weight tying: depth at a fixed parameter count).
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


def mlp(f_in: int, hidden: int, f_out: int) -> nn.Sequential:
    """Two-layer perceptron ``Linear(f_in, hidden) -> ReLU -> Linear(hidden, f_out)``."""
    return nn.Sequential(nn.Linear(f_in, hidden), nn.ReLU(), nn.Linear(hidden, f_out))


class HalfConv(nn.Module):
    """One direction of the bipartite convolution.

    Guarantees: destination nodes without incident edges (degree 0) receive a
    zero aggregate and are still updated by ``LayerNorm(h_dst + upd([h_dst, 0]))``,
    so isolated nodes never produce NaN. An empty edge set is handled.
    """

    def __init__(self, hidden: int, F_edge: int, dropout: float = 0.0):
        super().__init__()
        self.hidden = int(hidden)
        self.msg = mlp(2 * hidden + F_edge, hidden, hidden)
        self.upd = mlp(2 * hidden, hidden, hidden)
        self.drop = nn.Dropout(float(dropout))
        self.norm = nn.LayerNorm(hidden)

    def forward(self, h_src: torch.Tensor, h_dst: torch.Tensor, src_idx: torch.Tensor,
                dst_idx: torch.Tensor, edge_feat: torch.Tensor) -> torch.Tensor:
        """Update destination embeddings from source embeddings along the edges.

        `h_src` (N_src, hidden), `h_dst` (N_dst, hidden), `src_idx`/`dst_idx` (E,) long,
        `edge_feat` (E, F_edge).  Returns (N_dst, hidden).
        """
        n_dst = h_dst.shape[0]
        m = self.msg(torch.cat([h_src[src_idx], h_dst[dst_idx], edge_feat], dim=-1))
        agg = h_dst.new_zeros((n_dst, self.hidden)).index_add(0, dst_idx, m)
        deg = h_dst.new_zeros((n_dst,)).index_add(0, dst_idx, h_dst.new_ones((dst_idx.shape[0],)))
        agg = agg / deg.clamp(min=1.0).unsqueeze(-1)
        return self.norm(h_dst + self.drop(self.upd(torch.cat([h_dst, agg], dim=-1))))


class BipartiteEncoder(nn.Module):
    """Bipartite variable-row encoder returning ``(h_var, h_con)`` of width `hidden`.

    Parameters: feature widths `F_var`, `F_con`, `F_edge` (read from the data, never
    hard-coded), `hidden`, number of message-passing `layers`, `dropout` (applied
    inside the update MLPs, active only in training mode), and the optional global
    feature (`F_global`, `use_global`).  When `use_global` is True the global
    vector of each graph is embedded and added to every variable and row node of
    that graph after the input MLPs. Otherwise `global_feat` is ignored entirely.

    ``grad_checkpoint`` (a plain attribute: it is not part of the
    architecture, the state dict or the stored denoiser config) makes each half-convolution run
    under ``torch.utils.checkpoint`` while the module is in training mode with gradients enabled:
    its per-nonzero activations are recomputed in the backward pass instead of being stored. The
    output and the gradients are unchanged. `cgmde.train.train` sets it from
    ``TrainConfig.grad_checkpoint``. Inference (eval mode or no_grad) never checkpoints.
    """

    def __init__(self, F_var: int, F_con: int, F_edge: int, hidden: int = 128, layers: int = 4,
                 dropout: float = 0.0, F_global: int = 0, use_global: bool = False):
        super().__init__()
        if hidden <= 0 or layers <= 0:
            raise ValueError("hidden and layers must be positive")
        if not (0.0 <= float(dropout) < 1.0):
            raise ValueError("dropout must be in [0, 1)")
        if use_global and F_global <= 0:
            raise ValueError("use_global=True requires F_global > 0")
        self.F_var, self.F_con, self.F_edge, self.F_global = int(F_var), int(F_con), int(F_edge), int(F_global)
        self.hidden, self.layers, self.use_global = int(hidden), int(layers), bool(use_global)
        self.var_in = nn.Sequential(mlp(F_var, hidden, hidden), nn.LayerNorm(hidden))
        self.con_in = nn.Sequential(mlp(F_con, hidden, hidden), nn.LayerNorm(hidden))
        self.glob_in = mlp(F_global, hidden, hidden) if use_global else None
        self.v2c = nn.ModuleList([HalfConv(hidden, F_edge, dropout) for _ in range(layers)])
        self.c2v = nn.ModuleList([HalfConv(hidden, F_edge, dropout) for _ in range(layers)])
        self.grad_checkpoint = False

    def forward(self, var_feat: torch.Tensor, con_feat: torch.Tensor, edge_var: torch.Tensor,
                edge_con: torch.Tensor, edge_feat: torch.Tensor, var_batch: torch.Tensor | None = None,
                con_batch: torch.Tensor | None = None, global_feat: torch.Tensor | None = None
                ) -> tuple[torch.Tensor, torch.Tensor]:
        """Encode one batch.

        Returns ``(h_var (N_var, hidden), h_con (N_con, hidden))``.  Raises
        ``ValueError`` when a feature width differs from the constructor's, or when
        `use_global` is set and `global_feat` / the batch vectors are missing.
        Guarantees: finite output for finite input, including isolated nodes and
        graphs without edges.
        """
        if var_feat.shape[1] != self.F_var or con_feat.shape[1] != self.F_con or edge_feat.shape[1] != self.F_edge:
            raise ValueError(f"feature widths (F_var={var_feat.shape[1]}, F_con={con_feat.shape[1]}, "
                             f"F_edge={edge_feat.shape[1]}) do not match the encoder "
                             f"({self.F_var}, {self.F_con}, {self.F_edge})")
        hv = self.var_in(var_feat)
        hc = self.con_in(con_feat)
        if self.use_global:
            if global_feat is None or var_batch is None or con_batch is None:
                raise ValueError("use_global=True needs global_feat, var_batch and con_batch")
            if global_feat.shape[1] != self.F_global:
                raise ValueError(f"F_global={global_feat.shape[1]} does not match the encoder ({self.F_global})")
            g = self.glob_in(global_feat)                          # (n_graphs, hidden)
            hv = hv + g[var_batch]
            hc = hc + g[con_batch]
        if getattr(self, "grad_checkpoint", False) and self.training and torch.is_grad_enabled():
            # recompute each half-convolution in backward. The RNG state is replayed (dropout)
            for v2c, c2v in zip(self.v2c, self.c2v):
                hc = checkpoint(v2c, hv, hc, edge_var, edge_con, edge_feat,
                                use_reentrant=False, preserve_rng_state=True)
                hv = checkpoint(c2v, hc, hv, edge_con, edge_var, edge_feat,
                                use_reentrant=False, preserve_rng_state=True)
            return hv, hc
        for v2c, c2v in zip(self.v2c, self.c2v):
            hc = v2c(hv, hc, edge_var, edge_con, edge_feat)
            hv = c2v(hc, hv, edge_con, edge_var, edge_feat)
        return hv, hc


# ---------------------------------------------------------------------------
# the edge-gated residual encoder (DenoiserConfig.encoder = "gated")
# ---------------------------------------------------------------------------
class GatedHalfConv(nn.Module):
    """One direction (source -> destination) of the edge-gated convolution, width ``d = hidden``.

    For every nonzero joining source node ``j`` and destination node ``i``, with edge state ``e_ij``::

        g_ij = W_g [h_src_j, h_dst_i, e_ij] + b_g          gate pre-activation (ONE Linear(3d, d))
        m_ij = sigmoid(g_ij) * (W_m h_src_j + b_m)         gated message
        S_i  = sum_j m_ij,   M_i = S_i / max(deg_i, 1)      sum and mean over the incident nonzeros
        h_dst_i <- h_dst_i + Dropout(ReLU(LN(W_u h_dst_i + b_u + a * M_i + s * S_i)))

    ``a`` (``mean_scale``, initialised to ones) and ``s`` (``sum_scale``, initialised to zeros) are
    per-channel weights, so the module starts as a gated MEAN aggregator and learns, channel by
    channel, how much of the degree-scaled SUM to add (counts and row activities ``sum_j a_ij x_j``
    are sums, which a mean cannot express). ``deg_i`` is the number of incident nonzeros (the caller
    passes ``1 / max(deg, 1)``). The node-side products of ``W_g`` are computed per node and then
    gathered (``(W h)[idx] = W (h[idx])``): the same function as the Linear on the concatenation
    without materialising the (E, 3d) concatenation.

    Returns ``(h_dst_new (N_dst, d), g (E, d))``: the round reuses the gate pre-activation of its
    second half-convolution as the edge update (:class:`GatedRound`). Guarantees: a destination
    without incident nonzeros gets ``S = M = 0`` and is still updated (never NaN). An empty edge set
    is handled.
    """

    def __init__(self, hidden: int, dropout: float = 0.0):
        super().__init__()
        d = int(hidden)
        self.hidden = d
        self.gate = nn.Linear(3 * d, d)
        self.msg = nn.Linear(d, d)
        self.upd = nn.Linear(d, d)
        self.mean_scale = nn.Parameter(torch.ones(d))
        self.sum_scale = nn.Parameter(torch.zeros(d))
        self.norm = nn.LayerNorm(d)
        self.drop = nn.Dropout(float(dropout))

    def forward(self, h_src: torch.Tensor, h_dst: torch.Tensor, src_idx: torch.Tensor, dst_idx: torch.Tensor,
                e: torch.Tensor, inv_deg: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """`h_src` (N_src, d), `h_dst` (N_dst, d), `src_idx` / `dst_idx` (E,) long, `e` (E, d), `inv_deg` (N_dst, 1)."""
        d = self.hidden
        w = self.gate.weight                                   # (d, 3d): [source | destination | edge] columns
        g = (F.linear(h_src, w[:, :d], self.gate.bias)[src_idx]
             + F.linear(h_dst, w[:, d:2 * d])[dst_idx]
             + F.linear(e, w[:, 2 * d:]))
        m = torch.sigmoid(g) * self.msg(h_src)[src_idx]
        s = h_dst.new_zeros((h_dst.shape[0], d)).index_add(0, dst_idx, m)
        agg = self.mean_scale * (s * inv_deg) + self.sum_scale * s
        return h_dst + self.drop(torch.relu(self.norm(self.upd(h_dst) + agg))), g


class GatedRound(nn.Module):
    """One round of :class:`GatedBipartiteEncoder`: variables -> rows, rows -> variables, then the edge state.

    ``h_con <- v2c(h_var, h_con, e)``, ``h_var <- c2v(h_con, h_var, e)``, and, unless it is the encoder's
    last round, ``e <- e + Dropout(ReLU(LN(g)))`` with ``g`` the gate pre-activation of the rows -> variables
    half-convolution (the edge rule of the residual gated graph convnet, applied once per round). A
    round built with ``edge_update=False`` (the last round of an untied encoder) has no edge LayerNorm:
    every parameter of the encoder receives a gradient.
    """

    def __init__(self, hidden: int, dropout: float = 0.0, edge_update: bool = True):
        super().__init__()
        self.v2c = GatedHalfConv(hidden, dropout)
        self.c2v = GatedHalfConv(hidden, dropout)
        self.edge_norm = nn.LayerNorm(int(hidden)) if edge_update else None
        self.drop = nn.Dropout(float(dropout))

    def forward(self, hv: torch.Tensor, hc: torch.Tensor, e: torch.Tensor, edge_var: torch.Tensor,
                edge_con: torch.Tensor, inv_deg_var: torch.Tensor, inv_deg_con: torch.Tensor,
                update_edges: bool) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        hc, _ = self.v2c(hv, hc, edge_var, edge_con, e, inv_deg_con)
        hv, g = self.c2v(hc, hv, edge_con, edge_var, e, inv_deg_var)
        if update_edges:
            if self.edge_norm is None:
                raise RuntimeError("this round was built without an edge update (edge_update=False)")
            e = e + self.drop(torch.relu(self.edge_norm(g)))
        return hv, hc, e


class GatedBipartiteEncoder(nn.Module):
    """Edge-gated residual bipartite encoder returning ``(h_var, h_con)`` of width `hidden` (``encoder = "gated"``).

    Inputs as :class:`BipartiteEncoder` (variables and rows embedded by ``mlp + LayerNorm``, the optional
    global feature added to every node after them). The EDGE STATE starts as ``LayerNorm(mlp(edge_feat))``,
    one ``hidden``-wide vector per nonzero. `layers` rounds of :class:`GatedRound` follow. Round ``r`` runs
    weight set ``r mod n_sets`` with ``n_sets = blocks`` when ``blocks > 0`` (weight tying: the
    ``blocks``-round network iterated cyclically, so depth grows at a fixed parameter count) and
    ``n_sets = layers`` when ``blocks = 0`` (untied, the default). ``h_var`` leaves through a final
    LayerNorm (the candidate head reads it). ``h_con`` is the rows' residual stream after the last round
    (the denoiser does not read it, so it gets no output LayerNorm whose parameters would never train).

    ``dropout`` acts on the residual branches (nodes and edges), in training mode only. ``grad_checkpoint``
    is a plain attribute as in :class:`BipartiteEncoder` (not part of the architecture, the state dict or the
    stored config): it recomputes each ROUND in the backward pass while the module is in training mode
    with gradients enabled -- the per-nonzero activations a round saves for backward (about nine (E, hidden)
    float tensors) are then held for one round at a time, and the
    round inputs ``(h_var, h_con, e)`` for every round (the edge state: one (E, hidden) tensor per round).
    Outputs and gradients are unchanged.

    Guarantees (tests/test_gated_encoder.py): permutation equivariance over the variables, the rows and the
    nonzeros of each graph. Batch independence (no statistic crosses graphs: LayerNorm, never BatchNorm).
    Finite output for finite input, including isolated nodes, graphs without edges and one-node graphs.
    """

    def __init__(self, F_var: int, F_con: int, F_edge: int, hidden: int = 128, layers: int = 4, blocks: int = 0,
                 dropout: float = 0.0, F_global: int = 0, use_global: bool = False):
        super().__init__()
        if hidden <= 0 or layers <= 0:
            raise ValueError("hidden and layers must be positive")
        if blocks < 0 or (blocks > 0 and blocks >= layers):
            raise ValueError(f"blocks={blocks} must be 0 (one weight set per round) or in [1, layers={layers})")
        if not (0.0 <= float(dropout) < 1.0):
            raise ValueError("dropout must be in [0, 1)")
        if use_global and F_global <= 0:
            raise ValueError("use_global=True requires F_global > 0")
        self.F_var, self.F_con, self.F_edge, self.F_global = int(F_var), int(F_con), int(F_edge), int(F_global)
        self.hidden, self.layers, self.blocks, self.use_global = int(hidden), int(layers), int(blocks), bool(use_global)
        self.var_in = nn.Sequential(mlp(F_var, hidden, hidden), nn.LayerNorm(hidden))
        self.con_in = nn.Sequential(mlp(F_con, hidden, hidden), nn.LayerNorm(hidden))
        self.edge_in = nn.Sequential(mlp(F_edge, hidden, hidden), nn.LayerNorm(hidden))
        self.glob_in = mlp(F_global, hidden, hidden) if use_global else None
        n_sets = self.blocks or self.layers
        # the edge state is updated after every round but the last. A weight set used only by the last round
        # (the last set of an untied encoder) needs no edge LayerNorm
        self.rounds = nn.ModuleList([GatedRound(hidden, dropout, edge_update=k < self.layers - 1)
                                     for k in range(n_sets)])
        self.out_norm = nn.LayerNorm(hidden)
        self.grad_checkpoint = False

    def round_block(self, r: int) -> GatedRound:
        """The weight set run by round `r` (0-based): ``rounds[r mod len(rounds)]``."""
        return self.rounds[r % len(self.rounds)]

    def forward(self, var_feat: torch.Tensor, con_feat: torch.Tensor, edge_var: torch.Tensor,
                edge_con: torch.Tensor, edge_feat: torch.Tensor, var_batch: torch.Tensor | None = None,
                con_batch: torch.Tensor | None = None, global_feat: torch.Tensor | None = None
                ) -> tuple[torch.Tensor, torch.Tensor]:
        """Encode one batch: ``(h_var (N_var, hidden), h_con (N_con, hidden))``. Raises as :class:`BipartiteEncoder`."""
        if var_feat.shape[1] != self.F_var or con_feat.shape[1] != self.F_con or edge_feat.shape[1] != self.F_edge:
            raise ValueError(f"feature widths (F_var={var_feat.shape[1]}, F_con={con_feat.shape[1]}, "
                             f"F_edge={edge_feat.shape[1]}) do not match the encoder "
                             f"({self.F_var}, {self.F_con}, {self.F_edge})")
        hv = self.var_in(var_feat)
        hc = self.con_in(con_feat)
        e = self.edge_in(edge_feat)
        if self.use_global:
            if global_feat is None or var_batch is None or con_batch is None:
                raise ValueError("use_global=True needs global_feat, var_batch and con_batch")
            if global_feat.shape[1] != self.F_global:
                raise ValueError(f"F_global={global_feat.shape[1]} does not match the encoder ({self.F_global})")
            g = self.glob_in(global_feat)                          # (n_graphs, hidden)
            hv = hv + g[var_batch]
            hc = hc + g[con_batch]
        ones = hv.new_ones((edge_var.shape[0],))
        inv_deg_var = hv.new_zeros((hv.shape[0],)).index_add(0, edge_var, ones).clamp(min=1.0).reciprocal().unsqueeze(-1)
        inv_deg_con = hc.new_zeros((hc.shape[0],)).index_add(0, edge_con, ones).clamp(min=1.0).reciprocal().unsqueeze(-1)
        ckpt = getattr(self, "grad_checkpoint", False) and self.training and torch.is_grad_enabled()
        for r in range(self.layers):
            blk, upd = self.round_block(r), r < self.layers - 1
            if ckpt:
                # recompute the round in backward. The RNG state is replayed (dropout)
                hv, hc, e = checkpoint(blk, hv, hc, e, edge_var, edge_con, inv_deg_var, inv_deg_con, upd,
                                       use_reentrant=False, preserve_rng_state=True)
            else:
                hv, hc, e = blk(hv, hc, e, edge_var, edge_con, inv_deg_var, inv_deg_con, upd)
        return self.out_norm(hv), hc


def gated_encoder_params(F_var: int, F_con: int, F_edge: int, hidden: int, layers: int, blocks: int = 0,
                         F_global: int = 0, use_global: bool = False) -> int:
    """Closed-form parameter count of :class:`GatedBipartiteEncoder` (tested equal to the module's).

    With ``d = hidden`` and ``n = blocks or layers`` weight sets: input MLPs + LayerNorms
    ``(F + 1) d + d^2 + 3 d`` for each of variables, rows and edges. Per half-convolution ``5 d^2 + 7 d``
    (gate ``3 d^2 + d``, message and update ``d^2 + d`` each, mean / sum scales and LayerNorm ``2 d`` each).
    Per weight set two half-convolutions plus the edge LayerNorm ``2 d`` (absent from the last set of an
    untied encoder). The output LayerNorm ``2 d``. The global MLP ``(F_global + 1) d + d^2 + d`` when used.
    """
    d = int(hidden)
    n = int(blocks) or int(layers)
    n_edge_norm = n if int(blocks) else n - 1                  # untied: no edge LayerNorm in the last round
    inputs = sum((int(f) + 1) * d + d * d + 3 * d for f in (F_var, F_con, F_edge))
    glob = (int(F_global) + 1) * d + d * d + d if use_global else 0
    return inputs + glob + n * 2 * (5 * d * d + 7 * d) + n_edge_norm * 2 * d + 2 * d


__all__ = ["BipartiteEncoder", "HalfConv", "mlp", "GatedBipartiteEncoder", "GatedRound", "GatedHalfConv",
           "gated_encoder_params"]
