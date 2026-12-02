import pytest

from cgmde.config import ExperimentConfig, apply_overrides, reference_config, solver_free_config
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
#: configs/c2.yaml = tests/recipeA.yaml (the base recipe) with these overrides
C2_OVERRIDES = ["train.steps=40000", "train.max_batch_instances=2", "train.warmup_steps=1000",
                "train.instance_order=epoch", "train.lr=0.0002", "train.lr_final=3e-05", "train.pool_rho=0.0",
                "train.pool_beta=20", "model.encoder=gated", "model.hidden=136", "model.layers=12",
                "model.gated_blocks=4"]


def test_roundtrip_and_hash(tmp_path):
    c = reference_config()
    c.validate()
    h = c.config_hash()
    p = str(tmp_path / "c.yaml")
    c.save_yaml(p)
    back = ExperimentConfig.load_yaml(p)
    assert back == c and back.config_hash() == h
    d = c.to_dict()
    assert ExperimentConfig.from_dict(d) == c


def test_hash_changes_with_fields():
    a, b = reference_config(), solver_free_config()
    b.validate()
    assert a.config_hash() != b.config_hash()
    assert b.controller.m_stop_frac == 0.0


def test_unknown_key_rejected():
    with pytest.raises(ValueError):
        ExperimentConfig.from_dict({"controller": {"bogus": 1}})


# ---------------------------------------------------------------------------
# literal hashes: rows and checkpoints carry config_hash, so the hash of an existing configuration
# must never move
# ---------------------------------------------------------------------------
def test_default_hash_is_pinned():
    assert ExperimentConfig().config_hash() == "2ce4e9ead336"
    assert reference_config().config_hash() == "2ce4e9ead336"


def test_the_shipped_configs_hash_to_the_checkpoints_configuration():
    recipe = ExperimentConfig.load_yaml(str(ROOT / "tests" / "recipeA.yaml"))
    c2 = ExperimentConfig.load_yaml(str(ROOT / "configs" / "c2.yaml"))
    recipe.validate()
    c2.validate()
    assert recipe.config_hash() == "6959863eee07"
    assert c2.config_hash() == "fbab636c47e8"
    assert apply_overrides(recipe, C2_OVERRIDES) == c2


def test_level_law_is_hash_neutral_at_default_and_validated():
    """`diffusion.level_law` keeps every stored hash at its default and is validated."""
    base = ExperimentConfig()
    assert base.diffusion.level_law == "uniform"
    assert apply_overrides(base, ["diffusion.level_law=uniform"]).config_hash() == base.config_hash()
    full = apply_overrides(base, ["diffusion.level_law=full_mask"])
    full.validate()
    assert full.config_hash() != base.config_hash()
    with pytest.raises(AssertionError):
        apply_overrides(base, ["diffusion.level_law=bogus"]).validate()


def test_attention_fields_must_keep_their_defaults():
    base = ExperimentConfig()
    for item in ("model.encoder=transformer", "model.attn_heads=8", "model.ffn_mult=2", "model.attn_layers=1"):
        with pytest.raises(AssertionError):
            apply_overrides(base, [item]).validate()
    apply_overrides(base, ["model.encoder=gated", "model.gated_blocks=2"]).validate()
