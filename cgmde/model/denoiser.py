"""Categorical absorbing-mask denoiser over token candidates.

``Denoiser(cfg)`` encodes the bipartite graph with :class:`BipartiteEncoder` (or, by
``cfg.encoder``, the edge-gated :class:`cgmde.model.gnn.GatedBipartiteEncoder`. The registry is
:data:`ENCODER_BUILDERS`) and scores every candidate of every token with ONE shared head
``f([h_var[cand_var], phi(cand_feat)])``: for a VAR token the candidates are the
domain values of one variable (``cand_var`` repeats that variable, ``cand_feat``
carries value features). For a GROUP token the candidates are the alternatives'
variables (``cand_feat`` is all zeros by contract, so the head reduces to a
per-alternative score of the alternative's own embedding).  There is no MASK
output class. The loss supervises masked tokens only.

Numerical guarantees (all tested):
* inadmissible candidates get logit exactly -inf AFTER the head, so their
  probability is exactly 0 and they receive zero gradient.
* A token whose candidates are all inadmissible has log-probabilities -inf
  (never NaN).
Sampling is not done here: the reverse chain samples in
:class:`cgmde.controller.propose.Proposer`, in float64 numpy (never Gumbel-max in
float32).
No time / mask-fraction conditioning by default. The optional global feature is an
explicit flag in the config.
"""
from __future__ import annotations

import os
from dataclasses import asdict, dataclass, fields

import torch
import torch.nn as nn

from cgmde.config import ENCODERS
from cgmde.model.batch import GraphBatch, segment_logsumexp
from cgmde.model.gnn import BipartiteEncoder, GatedBipartiteEncoder, mlp

CHECKPOINT_FORMAT = "cgmde.denoiser"
CHECKPOINT_VERSION = 1
#: The DenoiserConfig fields of the encoder choice, absent from the dict of a "gnn" config.
_ENCODER_FIELDS = ("encoder", "heads", "ffn_mult", "attn_layers")
#: Defaults of (heads, ffn_mult, attn_layers), the fields of attention encoders, which this code does not include.
_ATTN_DEFAULTS = (4, 4, 0)
#: The DenoiserConfig fields that act only with encoder "gated", absent from the dict of every other encoder.
_GATED_FIELDS = ("gated_blocks",)


@dataclass(frozen=True, kw_only=True)
class DenoiserConfig:
    """Explicit architecture configuration. Stored verbatim in every checkpoint.

    Feature widths ``F_*`` come from the data (``GraphBatch.F_*``).  ``use_global``
    adds the graph-level feature to every node (an ablation, default off).

    ``encoder`` picks the network: ``"gnn"`` (the default) = :class:`BipartiteEncoder` with
    ``layers`` rounds. ``"gated"`` = :class:`cgmde.model.gnn.GatedBipartiteEncoder` with ``layers``
    edge-gated rounds of width ``hidden``, cycling through ``gated_blocks`` weight sets (0 = one per
    round, untied). ``heads``, ``ffn_mult`` and ``attn_layers`` belong to attention encoders that this
    code does not include and must keep their defaults.
    A field that does not act for the chosen encoder must keep its default (``ValueError``
    otherwise), so a configuration never carries a silent no-op.
    """
    F_var: int
    F_con: int
    F_edge: int
    F_cand: int
    F_global: int = 0
    hidden: int = 128
    layers: int = 4
    head_hidden: int = 128
    dropout: float = 0.0
    use_global: bool = False
    encoder: str = "gnn"
    heads: int = 4
    ffn_mult: int = 4
    attn_layers: int = 0
    gated_blocks: int = 0

    def __post_init__(self) -> None:
        for name in ("F_var", "F_con", "F_edge", "F_cand", "F_global"):
            if int(getattr(self, name)) < 0:
                raise ValueError(f"{name} must be >= 0")
        if self.hidden <= 0 or self.layers <= 0 or self.head_hidden <= 0:
            raise ValueError("hidden, layers and head_hidden must be positive")
        if not (0.0 <= float(self.dropout) < 1.0):
            raise ValueError("dropout must be in [0, 1)")
        if self.use_global and self.F_global <= 0:
            raise ValueError("use_global=True requires F_global > 0")
        if self.encoder not in ENCODERS:
            raise ValueError(f"encoder must be one of {ENCODERS}, got {self.encoder!r}")
        if self.heads <= 0 or self.ffn_mult <= 0 or self.attn_layers < 0:
            raise ValueError("heads and ffn_mult must be positive, attn_layers >= 0")
        if self.gated_blocks < 0:
            raise ValueError("gated_blocks must be >= 0")
        if self.encoder != "gated" and self.gated_blocks != 0:
            raise ValueError("gated_blocks acts only with encoder 'gated'")
        if (self.heads, self.ffn_mult, self.attn_layers) != _ATTN_DEFAULTS:
            raise ValueError("heads / ffn_mult / attn_layers belong to attention encoders and must keep their defaults")
        if self.encoder == "gated" and self.gated_blocks >= self.layers:
            raise ValueError(f"gated_blocks={self.gated_blocks} must be 0 (one weight set per round) "
                             f"or in [1, layers={self.layers})")

    def to_dict(self) -> dict:
        """Plain JSON-safe dict of all fields, except the fields that hold a default by construction.

        With ``encoder = "gnn"`` the four encoder fields (``encoder``, ``heads``, ``ffn_mult``,
        ``attn_layers``) are left out: they hold their defaults (``__post_init__``), and
        :meth:`from_dict` restores them. Likewise ``gated_blocks`` is stored only for
        ``encoder = "gated"`` (0 for every other encoder). "gated" stores every field.
        """
        d = asdict(self)
        if self.encoder == "gnn":
            for name in _ENCODER_FIELDS:
                del d[name]
        if self.encoder != "gated":
            for name in _GATED_FIELDS:
                del d[name]
        return d

    @staticmethod
    def from_dict(d: dict) -> "DenoiserConfig":
        """Inverse of :meth:`to_dict`. Unknown keys raise ``ValueError``. Missing encoder fields mean the graph network."""
        known = {f.name for f in fields(DenoiserConfig)}
        unknown = set(d) - known
        if unknown:
            raise ValueError(f"unknown DenoiserConfig keys: {sorted(unknown)}")
        return DenoiserConfig(**d)


# -- the encoder registry: DenoiserConfig.encoder -> the encoder module built from the config ------------------
def _build_gnn(cfg: DenoiserConfig) -> nn.Module:
    return BipartiteEncoder(cfg.F_var, cfg.F_con, cfg.F_edge, cfg.hidden, cfg.layers, cfg.dropout, cfg.F_global,
                            cfg.use_global)


def _build_gated(cfg: DenoiserConfig) -> nn.Module:
    return GatedBipartiteEncoder(cfg.F_var, cfg.F_con, cfg.F_edge, cfg.hidden, cfg.layers, cfg.gated_blocks,
                                 cfg.dropout, cfg.F_global, cfg.use_global)


#: ``DenoiserConfig.encoder`` -> builder of the encoder module (keys = :data:`cgmde.config.ENCODERS`). Every encoder
#: takes the forward arguments of :class:`BipartiteEncoder` and returns ``(h_var, h_con)`` of width ``hidden``.
ENCODER_BUILDERS = {"gnn": _build_gnn, "gated": _build_gated}
if tuple(ENCODER_BUILDERS) != tuple(ENCODERS):
    raise ImportError(f"the encoder registry {tuple(ENCODER_BUILDERS)} differs from cgmde.config.ENCODERS {ENCODERS}")


class Denoiser(nn.Module):
    """Encoder + shared candidate head producing one categorical per token.

    Parameters are initialised with torch's global RNG unless `init_seed` is
    given, in which case the initialisation is forked from that seed and the
    global RNG state is left untouched.  Dropout (if any) uses torch's global
    RNG in training mode.
    """

    def __init__(self, cfg: DenoiserConfig, init_seed: int | None = None):
        super().__init__()
        self.cfg = cfg
        if init_seed is None:
            self._build()
        else:
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(int(init_seed))
                self._build()

    def _build(self) -> None:
        # the encoder first, then phi and the head, always in this order (the same initialisation under the
        # same init_seed and RNG state)
        cfg = self.cfg
        self.encoder = ENCODER_BUILDERS[cfg.encoder](cfg)
        self.phi = mlp(cfg.F_cand, cfg.head_hidden, cfg.head_hidden)
        self.head = nn.Sequential(nn.Linear(cfg.hidden + cfg.head_hidden, cfg.head_hidden), nn.ReLU(),
                                  nn.Linear(cfg.head_hidden, cfg.head_hidden), nn.ReLU(),
                                  nn.Linear(cfg.head_hidden, 1))

    # -- forward -----------------------------------------------------------------
    def n_params(self) -> int:
        """Number of trainable parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def encode(self, batch: GraphBatch) -> tuple[torch.Tensor, torch.Tensor]:
        """Node embeddings ``(h_var (N_var, hidden), h_con (N_con, hidden))``."""
        return self.encoder(batch.var_feat, batch.con_feat, batch.edge_var, batch.edge_con, batch.edge_feat,
                            batch.var_batch, batch.con_batch,
                            batch.global_feat if self.cfg.use_global else None)

    def forward(self, batch: GraphBatch) -> torch.Tensor:
        """Candidate logits ``(N_cand,)`` float32. Inadmissible candidates are exactly -inf.

        Raises ``ValueError`` if ``batch.F_cand`` differs from the config.
        """
        if batch.F_cand != self.cfg.F_cand:
            raise ValueError(f"batch.F_cand={batch.F_cand} does not match the config ({self.cfg.F_cand})")
        h_var, _ = self.encode(batch)
        z = torch.cat([h_var[batch.cand_var], self.phi(batch.cand_feat)], dim=-1)
        logits = self.head(z).squeeze(-1).float()
        neg_inf = torch.full_like(logits, float("-inf"))
        return torch.where(batch.cand_admissible, logits, neg_inf)

    def log_probs(self, batch: GraphBatch, logits: torch.Tensor | None = None) -> torch.Tensor:
        """Per-token log-softmax over the token's candidates, ``(N_cand,)`` float32.

        `logits` defaults to ``self(batch)``.  Guarantees: for a token with at least
        one admissible candidate the exponentials sum to 1 over that token and are
        exactly 0 on inadmissible candidates. A token with no admissible candidate
        has all log-probabilities -inf, never NaN.
        """
        if logits is None:
            logits = self(batch)
        lse = segment_logsumexp(logits, batch.cand_tok, batch.N_tok)          # -inf for dead tokens
        lse_safe = torch.where(torch.isfinite(lse), lse, torch.zeros_like(lse))
        return logits - lse_safe[batch.cand_tok]                                # -inf - 0 = -inf

    # -- loss ------------------------------------------------------------------------
    @staticmethod
    def masked_nll(log_probs: torch.Tensor, batch: GraphBatch) -> torch.Tensor:
        """Weighted masked negative log-likelihood, a scalar.

        ``sum over tokens with tok_masked of loss_weight * (-log p(target)) / n_graphs``,
        where the target is the position of the clean candidate within the token
        (flat index ``token_offset + target``).  Raises ``ValueError`` if a masked
        token has no target, a target out of range, or an inadmissible target (the
        clean value can never be proved impossible by sound propagation, so this is
        a data bug).  No masked tokens -> 0.
        """
        sel = batch.tok_masked
        if not bool(sel.any()):
            return log_probs.masked_fill(~torch.isfinite(log_probs), 0.0).sum() * 0.0
        counts = batch.token_counts()
        tgt = batch.target[sel]
        if bool((tgt < 0).any()) or bool((tgt >= counts[sel]).any()):
            raise ValueError("every masked token needs a target in [0, n_candidates)")
        flat = batch.token_offsets()[sel] + tgt
        nll = -log_probs[flat]
        if bool(torch.isinf(nll).any()) or bool(torch.isnan(nll).any()):
            raise ValueError("a masked token's target candidate is inadmissible (log p = -inf)")
        return (batch.loss_weight[sel] * nll).sum() / float(batch.n_graphs)

    # -- persistence -----------------------------------------------------------------
    def save(self, path: str | os.PathLike) -> None:
        """Write ``{format, version, config, state_dict, n_params}`` with ``torch.save``."""
        payload = {"format": CHECKPOINT_FORMAT, "version": CHECKPOINT_VERSION, "config": self.cfg.to_dict(),
                   "state_dict": {k: v.detach().cpu() for k, v in self.state_dict().items()},
                   "n_params": self.n_params()}
        torch.save(payload, os.fspath(path))

    @staticmethod
    def load(path: str | os.PathLike, device: torch.device | str = "cpu") -> "Denoiser":
        """Rebuild a :class:`Denoiser` from :meth:`save` output, on `device`, in eval mode.

        Guarantees: the returned model's config equals the saved one and its
        forward reproduces the saved model's logits bit-for-bit on the same device.
        Raises ``ValueError`` for a file that is not a denoiser checkpoint.
        """
        payload = torch.load(os.fspath(path), map_location="cpu", weights_only=True)
        if not isinstance(payload, dict) or payload.get("format") != CHECKPOINT_FORMAT:
            raise ValueError(f"{path}: not a {CHECKPOINT_FORMAT} checkpoint")
        model = Denoiser(DenoiserConfig.from_dict(payload["config"]))
        model.load_state_dict(payload["state_dict"])
        return model.to(torch.device(device)).eval()


__all__ = ["DenoiserConfig", "Denoiser", "CHECKPOINT_FORMAT", "CHECKPOINT_VERSION", "ENCODER_BUILDERS"]
