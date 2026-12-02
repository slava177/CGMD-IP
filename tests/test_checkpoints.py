"""The released checkpoints (checkpoints/<family>_s<seed>.pt): they load with this code, their stored
configuration is configs/c2.yaml up to the per-run seed, and a forward pass is finite."""
from pathlib import Path

import numpy as np
import pytest

from cgmde.config import ExperimentConfig

ROOT = Path(__file__).resolve().parents[1]
CKPTS = sorted((ROOT / "checkpoints").glob("*.pt"))
FAMILIES = {"setcover": "setcover", "facility": "facility", "indset": "indset", "auction": "auction"}


@pytest.mark.skipif(not CKPTS, reason="no checkpoints/*.pt in this checkout")
@pytest.mark.parametrize("path", CKPTS, ids=[p.stem for p in CKPTS])
def test_a_released_checkpoint_loads_and_matches_configs_c2(path):
    torch = pytest.importorskip("torch")
    from cgmde.features import build_graph_dict, build_static
    from cgmde.generators import ecole_gen as ES
    from cgmde.model.batch import GraphBatch
    from cgmde.state import PartialState
    from cgmde.train.train import load_checkpoint

    model, cfg, feat_cfg, meta = load_checkpoint(path, "cpu")
    family, _, seed = path.stem.rpartition("_s")
    assert family in FAMILIES and meta["seed"] == int(seed) == cfg.train.seed
    c2 = ExperimentConfig.load_yaml(str(ROOT / "configs" / "c2.yaml"))
    assert cfg.replace(train=cfg.train.replace(seed=0)) == c2
    assert meta["config_hash"] == cfg.config_hash()
    assert model.cfg.encoder == "gated" and model.cfg.gated_blocks == 4
    inst = ES.sample(family, 1, "tiny")
    static = build_static(inst, feat_cfg, None, None, None)
    g = build_graph_dict(static, PartialState(inst), cfg=feat_cfg)
    with torch.no_grad():
        lp = model.log_probs(GraphBatch.collate([g], "cpu")).numpy()
    assert np.isfinite(lp).all()
