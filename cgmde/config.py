"""Explicit, hashable configuration objects (no environment-variable toggles).

Every experiment pins one `ExperimentConfig`. Its `config_hash()` is written into every result row
and every checkpoint, so rows produced under different configurations can be told apart.
`load_checkpoint` re-hashes the configuration a checkpoint stores, and `ExperimentConfig.from_dict`
refuses unknown keys, so every field the released checkpoints store is kept below with its default,
also where this code does not read it.
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
import typing
from dataclasses import asdict, dataclass, field, fields
from typing import Any

import yaml


def _from_dict(cls, d: dict):
    hints = typing.get_type_hints(cls)
    kw = {}
    for f in fields(cls):
        if f.name not in d:
            continue
        v = d[f.name]
        t = hints.get(f.name, f.type)
        if dataclasses.is_dataclass(t) and isinstance(v, dict):
            v = _from_dict(t, v)
        elif t is tuple and isinstance(v, list):
            v = tuple(v)
        kw[f.name] = v
    unknown = set(d) - {f.name for f in fields(cls)}
    if unknown:
        raise ValueError(f"unknown config keys for {cls.__name__}: {sorted(unknown)}")
    return cls(**kw)


#: Field metadata key. A field carrying ``metadata={HASH_NEUTRAL_AT_DEFAULT: True}`` is left out of
#: `config_hash` while it holds its default value, so adding it does not change the hash of any
#: existing configuration. It is used for fields that cannot change a result, such as a
#: memory/compute trade-off in training, and for switches that are off by default and whose default
#: reproduces the behaviour without them exactly, such as `ProposalConfig.source`. A non-default value
#: is hashed as usual, so it stays on record.
HASH_NEUTRAL_AT_DEFAULT = "hash_neutral_at_default"

#: Values of `ProposalConfig.source` (see there and `cgmde.controller.propose.Proposer`).
PRIOR_SOURCES = ("model", "lp", "lp_residual", "marginal", "uniform")
#: Values of `ModelConfig.encoder` (= `cgmde.model.denoiser.DenoiserConfig.encoder`, with the registry of builders
#: `cgmde.model.denoiser.ENCODER_BUILDERS`, keyed in this order).
ENCODERS = ("gnn", "gated")
#: Values of `TrainConfig.instance_order` (see there and `cgmde.train.data_loader.TrainSampler`).
INSTANCE_ORDERS = ("iid", "epoch")


def _drop_hash_neutral(obj, d: dict) -> None:
    """Remove from `d` (``asdict(obj)``) the hash-neutral fields of `obj` that hold their default."""
    for f in fields(obj):
        v = getattr(obj, f.name)
        if dataclasses.is_dataclass(v):
            _drop_hash_neutral(v, d[f.name])
        elif f.metadata.get(HASH_NEUTRAL_AT_DEFAULT) and v == f.default:
            del d[f.name]


class _Base:
    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict):
        return _from_dict(cls, d)

    def hash_dict(self) -> dict:
        """`to_dict` without the hash-neutral fields at their defaults: what `config_hash` hashes."""
        d = asdict(self)
        _drop_hash_neutral(self, d)
        return d

    def config_hash(self) -> str:
        s = json.dumps(self.hash_dict(), sort_keys=True, default=str)
        return hashlib.sha256(s.encode()).hexdigest()[:12]

    def save_yaml(self, path: str) -> None:
        with open(path, "w") as f:
            yaml.safe_dump(self.to_dict(), f, sort_keys=True)

    @classmethod
    def load_yaml(cls, path: str):
        with open(path) as f:
            return cls.from_dict(yaml.safe_load(f) or {})

    def replace(self, **kw):
        return dataclasses.replace(self, **kw)


@dataclass
class DiffusionConfig(_Base):
    K: int = 64                       # training grid of masking levels
    schedule: str = "linear"          # training schedule (the objective is schedule-invariant)
    stratified_levels: bool = True    # low-discrepancy level sampling within a batch
    #: Level law of the training states: "uniform" = k ~ U{1..K} (stratified or iid per
    #: `stratified_levels`), the absorbing-diffusion objective. "full_mask" = k = K for every training
    #: state, i.e. a one-step predictor trained on the same data and labels. Hash-neutral at its default.
    level_law: str = field(default="uniform", metadata={HASH_NEUTRAL_AT_DEFAULT: True})
    loss_weighting: str = "nelbo"     # nelbo | unweighted | hybrid
    hybrid_lambda: float = 0.01
    # not read by the code (the global time feature is ModelConfig.use_global). Kept so stored
    # configurations load and hash identically
    time_conditioning: bool = False


@dataclass
class ModelConfig(_Base):
    hidden: int = 128
    layers: int = 4
    head_hidden: int = 128
    dropout: float = 0.0
    lp_features: bool = True          # root-LP value / fractionality / reduced cost as inputs
    dynamic_row_features: bool = True # residual activity slack per row
    propagate_training_states: bool = False   # run propagation on masked training states
    use_global: bool = False          # mask-fraction global feature (time conditioning)
    #: Propagated training states, part 2. Both fields act only together with
    #: ``propagate_training_states = true`` (``ExperimentConfig.validate`` rejects them otherwise),
    #: only change the TRAINING path of `cgmde.features.build_graph_dict` (inference features come
    #: from the controller's PartialState) and are hash-neutral at their default (False).
    #:
    #: ``train_state_dual_fixing``: the training-state propagator runs with DUAL FIXING, as the
    #: controller does with ``controller.dual_fixing=true``. Dual fixing is optimality-based, so it can
    #: fix a masked token to a value that contradicts the clean label (set cover: a redundant column of
    #: the label, all of whose rows the visible columns already cover, is fixed to 0). Such a token's
    #: label value is inadmissible, so its target becomes the fixed value, i.e. the effective label is
    #: x* = label with the dual fixings substituted. The dual-fixing guarantee makes it feasible and no
    #: more expensive, and it agrees with the label on every other token (`cgmde.features`,
    #: "Propagated training states").
    train_state_dual_fixing: bool = field(default=False, metadata={HASH_NEUTRAL_AT_DEFAULT: True})
    #: ``train_state_implied_visible``: a masked token that the propagator FIXED is presented as the
    #: controller presents it at inference (visible, at its fixed value, as an implication) and leaves the
    #: loss. With it off, such a token stays masked with a single admissible candidate: its loss term
    #: is exactly 0 either way (log p = 0 on a singleton), but the network then never sees a visible
    #: non-decision token in training, which is what every propagation implication looks like at
    #: inference.
    train_state_implied_visible: bool = field(default=False, metadata={HASH_NEUTRAL_AT_DEFAULT: True})
    #: The denoiser's encoder: "gnn" (the default) = `cgmde.model.gnn.BipartiteEncoder`, the bipartite
    #: graph network with `layers` rounds. "gated" = `cgmde.model.gnn.GatedBipartiteEncoder`, `layers`
    #: rounds of width `hidden` of edge-gated message passing on the same bipartite graph (an edge state
    #: per nonzero, a sigmoid gate on [h_src, h_dst, edge state] multiplying the messages, sum and mean
    #: aggregation, residual + LayerNorm), the head unchanged. The fields reach `DenoiserConfig` through
    #: `cgmde.train.train.make_model` (`attn_heads` as its `heads`). `attn_heads`, `ffn_mult` and
    #: `attn_layers` belong to attention encoders that this code does not include: they must keep their
    #: defaults (`validate`). All five are hash-neutral at their defaults.
    encoder: str = field(default="gnn", metadata={HASH_NEUTRAL_AT_DEFAULT: True})
    attn_heads: int = field(default=4, metadata={HASH_NEUTRAL_AT_DEFAULT: True})
    ffn_mult: int = field(default=4, metadata={HASH_NEUTRAL_AT_DEFAULT: True})
    attn_layers: int = field(default=0, metadata={HASH_NEUTRAL_AT_DEFAULT: True})
    #: Weight tying of the gated encoder: its `layers` rounds cycle through ``gated_blocks`` weight sets
    #: (round r runs set r mod gated_blocks), so depth grows at a fixed parameter count. 0 (the default) = one
    #: weight set per round (untied). Otherwise 1 <= gated_blocks < layers. Acts only with ``encoder = "gated"``
    #: (`validate`). Reaches `DenoiserConfig.gated_blocks` through `cgmde.train.train.make_model`. Hash-neutral at
    #: its default.
    gated_blocks: int = field(default=0, metadata={HASH_NEUTRAL_AT_DEFAULT: True})

    def feature_config(self):
        """The `cgmde.features.FeatureConfig` implied by this model config."""
        from cgmde.features import FeatureConfig
        return FeatureConfig(lp_features=self.lp_features,
                             dynamic_row_features=self.dynamic_row_features,
                             propagate_training_states=self.propagate_training_states,
                             use_global=self.use_global,
                             train_state_dual_fixing=self.train_state_dual_fixing,
                             train_state_implied_visible=self.train_state_implied_visible)


# NOTE: checkpoints store these defaults, and the sampler used for decoding is set by override strings
# (the FROZEN list of README.md). Do not change them: config_hash depends on them.
@dataclass
class ProposalConfig(_Base):
    reveal_policy: str = "fixed_confidence"   # fixed_confidence | binomial_random | exact_one_token
    confidence: str = "top_prob"              # top_prob | entropy | gumbel_top_prob
    gumbel_scale: float = 0.3
    n_levels: int = 32                        # inference reverse levels
    allocation: str = "linear"                # linear | cosine
    block_cap_abs: int = 16                   # B_max = max(block_cap_abs, ceil(block_cap_frac * n_tok))
    block_cap_frac: float = 0.02
    temperature: float = 1.0
    guidance_eta: float = 0.0                 # objective tilt strength. 0 = off
    guidance_clip: float = 5.0
    #: What the tilt `z - guidance_eta * g` uses as g. "reduced_cost" (the default): root-LP reduced
    #: costs times the distance from the LP value. It is identically zero on a degenerate root LP
    #: (zero duals). "objective": the objective coefficient itself, g_t(a) = c_i * value(a) / max|c|
    #: (c_v for a group alternative). It needs no LP and is zero only where an integer variable has
    #: c_i = 0.
    guidance_signal: str = "reduced_cost"
    #: COVER-AWARE decisions (0 = off, the default). A covering / partitioning row (">=" or "=" with a
    #: positive right-hand side, positive coefficients, binary token variables only) that is still
    #: unsatisfied and can be satisfied by only 2..`cover_max_support` free tokens is resolved by the
    #: CHAIN: it samples one supporter, proportionally to the proposal's probability of value 1, and
    #: sets it to 1 (at most `cover_decisions` such rows per block, fewest supporters first). Without
    #: it, the model can zero the cheap supporters one by one, and propagation then FORCES whichever
    #: column is left, often an expensive one. Decisions still go through propagation, so soundness is
    #: unchanged.
    cover_decisions: int = 0
    cover_max_support: int = 3
    in_block_propagation: bool = True         # propagate after every draw within a block
    admissible_filter: bool = True            # pass the admissible domains to the network
    #: NETWORK-FREE chain control: what supplies the per-token categoricals the controller samples
    #: from. "model" (the default): the denoiser. Otherwise the network is never called and a PRIOR
    #: takes its place, fed through the same masking, temperature, guidance, ordering, propagation
    #: and LP machinery, which tells whether the network or the controller does the work:
    #:   "lp"          root-LP values: VAR token p(v) ~ max(eps, 1 - |v - x_i|) (binary: p(1) = x_i
    #:                 clipped to [eps, 1 - eps]). GROUP alternative p ~ max(eps, x of that variable).
    #:   "lp_residual" the same, but from the residual LP re-solved on the CURRENT state's working
    #:                 bounds at every fresh state (root LP when that solve fails): the iterative one.
    #:   "marginal"    binary VAR p(1) = `prior_rho`, every other token uniform over its candidates.
    #:   "uniform"     every candidate equal.
    #: A static prior (lp, marginal, uniform) never changes between levels: with confidence order a
    #: 64-level chain then equals a 1-level chain up to random tie-breaks (see `Proposer`).
    source: str = field(default="model", metadata={HASH_NEUTRAL_AT_DEFAULT: True})
    #: Value-1 probability of a binary VAR token under `source = "marginal"`. Set it from the TRAIN
    #: pools' label density, never from validation or test data.
    prior_rho: float = field(default=0.05, metadata={HASH_NEUTRAL_AT_DEFAULT: True})
    #: Floor of every prior probability, keeping the log-probabilities finite.
    prior_eps: float = field(default=1e-6, metadata={HASH_NEUTRAL_AT_DEFAULT: True})


@dataclass
class ControllerConfig(_Base):
    proposal: ProposalConfig = field(default_factory=ProposalConfig)
    joint_check: bool = True                  # check the residual LP jointly over the block's rows
    a_max: int = 4                            # attempts per level before recovery
    lp_schedule: str = "every_block"          # never | every_block | every_4 | periodic | on_reduction
    #: How much of the instance the CHAIN must have fixed before an integral LP relaxation is
    #: allowed to END the attempt as a witness.
    #:
    #: The LP check does two different jobs: it PRUNES a block whose residual is infeasible or
    #: bounded above the cutoff (always on), and it ACCEPTS an integral residual relaxation as a
    #: finished solution (`cgmde/controller/decode.py`, `accept_witness` with source `lp_witness`).
    #: The second one ends the attempt on the spot, and when it fires early the chain does not decode
    #: the remaining tokens itself: the LP supplies the solution. 1.0 forbids the shortcut entirely and
    #: forces the chain to decode every token itself, which is what the CGMD-IP sampler uses. 0.0 is
    #: the default stored in the checkpoints.
    lp_witness_min_fixed_frac: float = 0.0
    #: Period, in PROPOSED blocks, of `lp_schedule = "periodic"` (the residual LP runs on every
    #: `lp_period`-th proposed block). A longer period is cheaper and lets the reverse chain decide
    #: more tokens between LP checks, at the price of detecting LP-infeasible or above-cutoff blocks later.
    lp_period: int = 4
    #: The LP witness may END an attempt only on every `lp_witness_period`-th proposed block (1 =
    #: every LP check, the default). Unlike a periodic LP, this keeps the LP's PRUNING on its full
    #: schedule and only spaces out the moments at which an integral relaxation may take over. An
    #: integral witness offered on another block is declined (counted in lp_witness_declined).
    lp_witness_period: int = 1
    #: Grid level an attempt ENTERS the reverse chain at. "top" (the default) always starts at level 0,
    #: the reveal coefficient of a fully masked state. "matched" enters at the level whose alpha
    #: matches the actual unmasked fraction (the rule a remask uses, `_Attempt.level_for_state`). It
    #: only changes attempts that start with tokens already fixed.
    entry_level: str = "top"
    #: Stored in the checkpoints' configurations and not read by this code (validated only).
    lns_reveal_policy: str = ""
    lns_confidence: str = ""
    lp_reduction_threshold: float = 0.25
    lp_time_limit: float = 1.0
    #: Residual threshold, stored in the checkpoints' configurations and not read by the chain, which
    #: decodes every token. The samplers record it as 0 (`cgmde.eval.run.sampling_config`).
    m_stop_frac: float = 0.2
    m_stop_min: int = 8
    r_max: int = 4                            # recoveries (rollbacks) per chain
    remask_policy: str = "conflict"           # none | random | conflict
    remask_neighbourhood: int = 8             # extra low-confidence decisions remasked on recovery
    # stored in the checkpoints' configurations and not read by this code. Kept so stored
    # configurations load and hash identically
    residual_warm_start: bool = True
    posthoc_repair: bool = False
    parallel_trajectories: int = 1
    #: DUAL FIXING in the propagator (`cgmde.propagate`, module docstring), False = off (the default
    #: stored in the checkpoints): an integer token variable whose move towards its cheaper bound can no
    #: longer violate any row is fixed there as an implication (set cover: a column whose rows are all
    #: covered -> 0). Optimality-based: at least one optimal completion always
    #: survives. It removes redundant columns that the chain would otherwise keep. The CGMD-IP sampler
    #: turns it on with ``controller.dual_fixing=true``.
    dual_fixing: bool = field(default=False, metadata={HASH_NEUTRAL_AT_DEFAULT: True})


@dataclass
class OuterConfig(_Base):
    """Fields stored in the checkpoints' configurations that this code does not read. They are kept so
    stored configurations load and hash identically."""

    lns: bool = True
    neighbourhood_policy: str = "confidence"  # random | tight_row | lp_frac | confidence
    neighbourhood_frac: float = 0.2
    neighbourhood_growth: float = 1.5
    delta_obj: str = "unit"                   # unit | rel1e-3 | rel1e-2
    solver_init_frac: float = 0.0
    restart_every: int = 5
    first_attempt_share: float = 0.5
    lns_attempt_share: float = 0.25
    max_nonimproving_rounds: int = 200
    stagnation_time_frac: float = 0.25
    max_rounds: int = 0


@dataclass
class TrainConfig(_Base):
    lr: float = 3e-4
    weight_decay: float = 0.01
    batch_nnz_cap: int = 2_000_000
    max_batch_instances: int = 32
    steps: int = 20000
    warmup_steps: int = 500
    grad_clip: float = 1.0
    pool_rho: float = 0.2                     # share of uniform weight mixed into the pool weights
    pool_beta: float = 2.0                    # sharpness of the quality weights over a pool
    val_every: int = 1000
    val_instances: int = 20
    #: Stored in the checkpoints' configurations and not read by this code (validation measures the NLL).
    val_budget_s: float = 5.0
    seed: int = 0
    device: str = "cuda"
    #: Recompute each encoder half-convolution in the backward pass instead of storing its
    #: per-nonzero activations (torch.utils.checkpoint), for about one extra encoder forward per
    #: step. Training only: the loss and the gradients are unchanged, so it is hash-neutral while off.
    grad_checkpoint: bool = field(default=False, metadata={HASH_NEUTRAL_AT_DEFAULT: True})
    #: Exponential moving average of the weights. 0 = off. With ema_frac > 0 a shadow copy is updated
    #: after every optimizer step with decay d_t = min(1 - 1 / (ema_frac * steps), (1 + t) / (10 + t)),
    #: an averaging window of ~ema_frac of the run, so the same value means the same relative window at
    #: every batch size, and written as ``last_ema.pt`` (same format as ``last.pt``). The raw weights,
    #: their trajectory and ``last.pt`` / ``best.pt`` are unchanged by it.
    ema_frac: float = field(default=0.0, metadata={HASH_NEUTRAL_AT_DEFAULT: True})
    #: The order of the training instances. "iid": every draw is uniform over the usable instances,
    #: with replacement. "epoch": each epoch is a fresh permutation of the usable instances drawn from
    #: the sampler's generator, so every instance is drawn exactly once per epoch
    #: (``steps * max_batch_instances`` = epochs x instances when the nonzero cap never binds, and `train`
    #: records the realised per-instance counts in result.json's ``visits``). Hash-neutral at its default.
    instance_order: str = field(default="iid", metadata={HASH_NEUTRAL_AT_DEFAULT: True})
    #: The learning rate at the last step: the cosine decays from ``lr`` to ``lr_final``. Negative (the
    #: default) = ``0.1 * lr``. ``0`` decays to zero. ``lr_final == lr`` is a constant rate after the
    #: warm-up. Hash-neutral at its default.
    lr_final: float = field(default=-1.0, metadata={HASH_NEUTRAL_AT_DEFAULT: True})


@dataclass
class EvalConfig(_Base):
    # budgets_s, decode_seeds, max_instances, split and device are not read by the code (the scripts
    # take them as command-line flags). They are kept so stored configurations load and hash
    # identically. scip_threads and scip_emphasis are not read either.
    budgets_s: tuple = (10.0, 60.0)
    decode_seeds: tuple = (0, 1)
    max_instances: int = 100
    split: str = "test"
    device: str = "cuda"
    scip_threads: int = 1
    scip_emphasis: str = "default"


@dataclass
class ExperimentConfig(_Base):
    name: str = "cgmd_ref"
    diffusion: DiffusionConfig = field(default_factory=DiffusionConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    controller: ControllerConfig = field(default_factory=ControllerConfig)
    outer: OuterConfig = field(default_factory=OuterConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    eval: EvalConfig = field(default_factory=EvalConfig)
    notes: str = ""

    def validate(self) -> None:
        p, c, o = self.controller.proposal, self.controller, self.outer
        assert p.reveal_policy in ("fixed_confidence", "binomial_random", "exact_one_token"), \
            f"controller.proposal.reveal_policy={p.reveal_policy!r}"
        assert p.confidence in ("top_prob", "entropy", "gumbel_top_prob"), \
            f"controller.proposal.confidence={p.confidence!r}"
        assert p.allocation in ("linear", "cosine"), f"controller.proposal.allocation={p.allocation!r}"
        assert p.guidance_signal in ("reduced_cost", "objective"), \
            f"controller.proposal.guidance_signal={p.guidance_signal!r}"
        assert int(p.cover_decisions) >= 0 and int(p.cover_max_support) >= 2, \
            "controller.proposal.cover_decisions must be >= 0 and cover_max_support >= 2"
        assert p.source in PRIOR_SOURCES, f"controller.proposal.source={p.source!r}"
        assert 0.0 < float(p.prior_rho) < 1.0, \
            f"controller.proposal.prior_rho must be in (0, 1), got {p.prior_rho}"
        assert 0.0 < float(p.prior_eps) < 0.5, \
            f"controller.proposal.prior_eps must be in (0, 0.5), got {p.prior_eps}"
        assert c.lp_schedule in ("never", "every_block", "every_4", "periodic", "on_reduction"), \
            f"controller.lp_schedule={c.lp_schedule!r}"
        assert int(c.lp_period) >= 1, f"controller.lp_period must be >= 1, got {c.lp_period}"
        assert int(c.lp_witness_period) >= 1, \
            f"controller.lp_witness_period must be >= 1, got {c.lp_witness_period}"
        assert c.entry_level in ("top", "matched"), f"controller.entry_level={c.entry_level!r}"
        assert c.lns_reveal_policy in ("", "fixed_confidence", "binomial_random", "exact_one_token"), \
            f"controller.lns_reveal_policy={c.lns_reveal_policy!r}"
        assert c.lns_confidence in ("", "top_prob", "entropy", "gumbel_top_prob"), \
            f"controller.lns_confidence={c.lns_confidence!r}"
        assert not c.lns_confidence or (c.lns_reveal_policy or p.reveal_policy) == "fixed_confidence", \
            "controller.lns_confidence only affects the fixed_confidence order (random orders ignore it)"
        assert 0.0 < float(o.first_attempt_share) <= 1.0, \
            f"outer.first_attempt_share must be in (0, 1], got {o.first_attempt_share}"
        assert 0.0 < float(o.lns_attempt_share) <= 1.0, \
            f"outer.lns_attempt_share must be in (0, 1], got {o.lns_attempt_share}"
        assert int(o.restart_every) >= 0, f"outer.restart_every must be >= 0, got {o.restart_every}"
        assert o.delta_obj in ("unit", "rel1e-3", "rel1e-2"), f"outer.delta_obj={o.delta_obj!r}"
        assert c.remask_policy in ("none", "random", "conflict"), f"controller.remask_policy={c.remask_policy!r}"
        assert o.neighbourhood_policy in ("random", "tight_row", "lp_frac", "confidence"), \
            f"outer.neighbourhood_policy={o.neighbourhood_policy!r}"
        assert self.diffusion.loss_weighting in ("nelbo", "unweighted", "hybrid")
        assert self.diffusion.level_law in ("uniform", "full_mask"), f"diffusion.level_law={self.diffusion.level_law!r}"
        assert self.train.instance_order in INSTANCE_ORDERS, f"train.instance_order={self.train.instance_order!r}"
        lf = float(self.train.lr_final)
        assert lf < 0 or lf <= float(self.train.lr), \
            f"train.lr_final={lf} must be negative (the 0.1 x lr default) or in [0, train.lr={self.train.lr}]"
        mdl = self.model
        assert mdl.propagate_training_states or not (mdl.train_state_dual_fixing or mdl.train_state_implied_visible), \
            "model.train_state_dual_fixing / model.train_state_implied_visible act only with " \
            "model.propagate_training_states=true"
        assert mdl.encoder in ENCODERS, f"model.encoder={mdl.encoder!r}"
        assert (int(mdl.attn_heads), int(mdl.ffn_mult), int(mdl.attn_layers)) == (4, 4, 0), \
            "model.attn_heads / ffn_mult / attn_layers belong to attention encoders and must keep their defaults"
        assert mdl.encoder == "gated" or int(mdl.gated_blocks) == 0, \
            "model.gated_blocks acts only with model.encoder=gated"
        assert int(mdl.gated_blocks) == 0 or 1 <= int(mdl.gated_blocks) < int(mdl.layers), \
            f"model.gated_blocks={mdl.gated_blocks} must be 0 (untied) or in [1, model.layers={mdl.layers})"
        assert 0.0 <= self.controller.m_stop_frac <= 1.0
        assert not (self.controller.posthoc_repair and self.controller.m_stop_frac > 0), \
            "post-hoc repair is only defined for the solver-free configuration"
        assert self.outer.solver_init_frac <= 0.05
        # `>=` is also False for NaN
        assert float(self.train.val_budget_s) >= 0.0, \
            f"train.val_budget_s must be >= 0, got {self.train.val_budget_s}"


def reference_config() -> ExperimentConfig:
    """The default configuration (the defaults every checkpoint stores)."""
    return ExperimentConfig()


def solver_free_config() -> ExperimentConfig:
    """The defaults with the residual threshold at 0, as the samplers record it (`cgmde.eval.run.sampling_config`)."""
    c = ExperimentConfig(name="cgmd_solver_free")
    c.controller = c.controller.replace(m_stop_frac=0.0, m_stop_min=0)
    return c


def apply_overrides(cfg: "_Base", items, prefix: str = ""):
    """Return a copy of `cfg` with ``KEY=VALUE`` overrides applied. KEY is a dotted path.

    ``prefix`` is prepended to every key, so ``apply_overrides(cfg, ["proposal.reveal_policy=
    binomial_random"], prefix="controller.")`` sets ``cfg.controller.proposal.reveal_policy``.
    Each VALUE is coerced to the type of the field's CURRENT value (bool accepts
    1/0/true/false/yes/no/on/off, and int, float and str as usual). Unknown keys, and keys naming a
    nested config section rather than a scalar field, raise ``ValueError``.

    KEY=VALUE rather than JSON on purpose: a shell that passes the command line through ``eval``
    strips JSON's quotes and splits it on the space after the colon.
    """
    out = cfg
    for item in items or []:
        if "=" not in item:
            raise ValueError(f"override expects KEY=VALUE, got {item!r}")
        key, _, raw = item.partition("=")
        path = (prefix + key.strip()).split(".")
        out = _set_path(out, path, raw.strip(), full=prefix + key.strip())
    return out


_TRUE = ("1", "true", "yes", "on")
_FALSE = ("0", "false", "no", "off")


def _set_path(node, path, raw: str, full: str):
    name = path[0]
    names = {f.name for f in fields(node)}
    if name not in names:
        raise ValueError(f"override {full!r}: {type(node).__name__} has no field {name!r}")
    cur = getattr(node, name)
    if len(path) > 1:
        if not dataclasses.is_dataclass(cur):
            raise ValueError(f"override {full!r}: {name!r} is a scalar, not a config section")
        return dataclasses.replace(node, **{name: _set_path(cur, path[1:], raw, full)})
    if dataclasses.is_dataclass(cur):
        raise ValueError(f"override {full!r}: {name!r} is a config section; set one of its fields "
                         f"with a dotted key, e.g. {full}.<field>=<value>")
    if isinstance(cur, bool):
        low = raw.lower()
        if low not in _TRUE + _FALSE:
            raise ValueError(f"override {full!r}: expected a boolean, got {raw!r}")
        val: Any = low in _TRUE
    elif isinstance(cur, int):
        try:
            val = int(raw)
        except ValueError:
            raise ValueError(f"override {full!r}: expected an integer, got {raw!r}") from None
    elif isinstance(cur, float):
        try:
            val = float(raw)
        except ValueError:
            raise ValueError(f"override {full!r}: expected a number, got {raw!r}") from None
    elif isinstance(cur, tuple):
        raise ValueError(f"override {full!r}: tuple-valued fields cannot be overridden")
    else:
        val = raw
    return dataclasses.replace(node, **{name: val})
