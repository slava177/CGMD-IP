"""Inference-time overrides: dotted KEY=VALUE paths into the configuration."""
import pytest

from cgmde.config import ExperimentConfig, apply_overrides


def test_dotted_paths_reach_nested_sections_and_coerce_types():
    c = ExperimentConfig()
    d = apply_overrides(c, ["proposal.reveal_policy=binomial_random", "lp_witness_min_fixed_frac=1",
                            "joint_check=off", "lp_period=3"], prefix="controller.")
    assert d.controller.proposal.reveal_policy == "binomial_random"
    assert d.controller.lp_witness_min_fixed_frac == 1.0
    assert isinstance(d.controller.lp_witness_min_fixed_frac, float)
    assert d.controller.joint_check is False and d.controller.lp_period == 3
    e = apply_overrides(c, ["outer.restart_every=0", "outer.first_attempt_share=1.0"])
    assert e.outer.restart_every == 0 and e.outer.first_attempt_share == 1.0
    # the original is untouched and the hash follows the change
    assert c.controller.proposal.reveal_policy == "fixed_confidence" and c.outer.restart_every == 5
    assert d.config_hash() != c.config_hash()
    assert apply_overrides(c, []).config_hash() == c.config_hash()


@pytest.mark.parametrize("bad", [
    "controller.proposal=binomial_random",     # a section
    "controller.nope=1",
    "outer.restart_every.x=1",
    "controller.joint_check=maybe",
    "controller.a_max=two",
    "noequals",
    "controller.lp_period=3.0",               # an int field: refused, and the message names the key
])
def test_bad_overrides_are_refused_up_front(bad):
    with pytest.raises(ValueError):
        apply_overrides(ExperimentConfig(), [bad])


