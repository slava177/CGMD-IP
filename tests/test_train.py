"""Tests for the training loop: sampling, loss, validation, checkpoints, CLI.

Everything runs on the CPU with tiny instances (15 rows x 30 columns set cover and a
5-class conflict instance) and a 9k-parameter denoiser, so the whole file finishes in a
few seconds.  Torch is pinned to one thread: on a many-core machine the per-op
threading overhead of these tiny graphs costs two orders of magnitude more than the
arithmetic.

The dataset is built once per module in a temporary directory with
`cgmde.data.dataset.write_instance` / `update_manifest` from hand-made, verified pools:
all-ones plus a greedy cover for set cover, the planted transversal plus greedy
transversals for the conflict instances.  One training instance gets a pool three times
larger than the others, which is what the instance-uniform sampling test needs.
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from cgmde.config import ExperimentConfig, reference_config  # noqa: E402
from cgmde.data.dataset import update_manifest, write_instance  # noqa: E402
from cgmde.data.pool import SolutionPool, quality_weights  # noqa: E402
from cgmde.generators import ecole_gen as ecole  # noqa: E402
from conflict_gen import ConflictParams, gen_conflict  # noqa: E402
from cgmde.instance import Instance  # noqa: E402
from cgmde.model.batch import GraphBatch  # noqa: E402
from cgmde.model.denoiser import Denoiser  # noqa: E402
from cgmde.train import train as train_mod  # noqa: E402
from cgmde.train.data_loader import DataError, InstanceStore, TrainSampler  # noqa: E402
from cgmde.train.train import (  # noqa: E402
    SELECTION_METRICS,
    evaluate_nll,
    load_checkpoint,
    lr_at,
    make_model,
    resolve_device,
    selection_key,
    train,
    val_levels,
    validation_examples,
)

REPO = Path(__file__).resolve().parents[1]
CPU = torch.device("cpu")


# ---------------------------------------------------------------------------
# dataset construction
# ---------------------------------------------------------------------------
def _greedy_cover(inst: Instance) -> np.ndarray | None:
    """A greedy min-cost set cover (best coverage gain per unit cost), or None."""
    A = inst.A.tocsc()
    covered = np.zeros(inst.m, dtype=bool)
    x = np.zeros(inst.n)
    while not covered.all():
        best, best_val = -1, 0.0
        for j in range(inst.n):
            rows = A.indices[A.indptr[j]:A.indptr[j + 1]]
            gain = int((~covered[rows]).sum())
            if gain == 0:
                continue
            val = gain / max(1e-9, float(inst.c[j]))
            if val > best_val:
                best, best_val = j, val
        if best < 0:
            return None
        x[best] = 1.0
        rows = A.indices[A.indptr[best]:A.indptr[best + 1]]
        covered[rows] = True
    return x


def _conflict_adjacency(inst: Instance) -> list[set[int]]:
    """Neighbour sets from the two-variable `<= 1` rows of a conflict instance."""
    A = inst.A.tocsr()
    adj: list[set[int]] = [set() for _ in range(inst.n)]
    n_cls = len(inst.groups or [])
    for j in range(n_cls, inst.m):
        sup = A.indices[A.indptr[j]:A.indptr[j + 1]]
        if len(sup) == 2:
            u, v = int(sup[0]), int(sup[1])
            adj[u].add(v)
            adj[v].add(u)
    return adj


def _greedy_transversal(inst: Instance, rng: np.random.Generator) -> np.ndarray | None:
    """One conflict-free pick per class in a random class order, cheapest first."""
    adj = _conflict_adjacency(inst)
    chosen: list[int] = []
    order = rng.permutation(len(inst.groups))
    for g in order:
        members = np.asarray(inst.groups[int(g)], dtype=np.int64)
        members = members[np.argsort(inst.c[members], kind="stable")]
        pick = next((int(v) for v in members if not any(u in adj[int(v)] for u in chosen)), None)
        if pick is None:
            return None
        chosen.append(pick)
    x = np.zeros(inst.n)
    x[chosen] = 1.0
    return x


def _pool_of(inst: Instance, candidates: list[np.ndarray | None]) -> SolutionPool:
    """A pool of the candidates that pass `inst.verify`, with their recomputed objectives."""
    X, objs = [], []
    for x in candidates:
        if x is None:
            continue
        ok, info = inst.verify(np.asarray(x, dtype=np.float64))
        if ok:
            X.append(np.asarray(x, dtype=np.float64))
            objs.append(float(info["objective"]))
    assert X, f"{inst.name}: no verified pool member"
    return SolutionPool(np.asarray(X), np.asarray(objs), ["given"] * len(X),
                        ref_status="feasible", ref_obj=float(min(objs)))


#: Which instance gets the 3x pool (a TRAIN set-cover instance).
BIG_POOL_SEED = 2


def _build_dataset(root: Path) -> dict:
    """Write the temporary dataset and return bookkeeping for the tests."""
    info: dict = {"train": [], "val": [], "pool_sizes": {}, "big_pool": None}
    sc_train, sc_val = [], []
    for seed in (1, 2, 3, 4):
        inst = ecole.sample("setcover", seed, n_rows=15, n_cols=30, density=0.2)
        rng = np.random.default_rng(seed)
        greedy = _greedy_cover(inst)
        cands: list[np.ndarray | None] = [np.ones(inst.n), greedy]
        n_extra = 7 if seed == BIG_POOL_SEED else 1     # 3x pool on one training instance
        for _ in range(n_extra):
            x = (greedy if greedy is not None else np.ones(inst.n)).copy()
            x[rng.choice(inst.n, size=2, replace=False)] = 1.0
            cands.append(x)
        pool = _pool_of(inst, cands)
        split = "train" if seed != 4 else "val"
        write_instance(root, "setcover", split, inst, pool)
        (sc_train if split == "train" else sc_val).append(inst.name)
        info[split].append(inst.name)
        info["pool_sizes"][inst.name] = len(pool)
        if seed == BIG_POOL_SEED:
            info["big_pool"] = inst.name
    update_manifest(root, "setcover", "train", sc_train)
    update_manifest(root, "setcover", "val", sc_val)

    for i, seed in enumerate((11, 12)):
        params = ConflictParams(n_classes=5, k=4, deg_ratio=0.3, cost_mode="neutral", plant=True)
        inst = gen_conflict(np.random.default_rng(seed), params, name=f"conflict_s{seed}")
        planted = np.zeros(inst.n)
        planted[np.asarray(inst.meta["planted"], dtype=np.int64)] = 1.0
        rng = np.random.default_rng(1000 + seed)
        cands = [planted] + [_greedy_transversal(inst, rng) for _ in range(2)]
        pool = _pool_of(inst, cands)
        split = "train" if i == 0 else "val"
        write_instance(root, "conflict", split, inst, pool)
        update_manifest(root, "conflict", split, [inst.name])
        info[split].append(inst.name)
        info["pool_sizes"][inst.name] = len(pool)
    return info


@pytest.fixture(scope="module")
def data(tmp_path_factory) -> dict:
    root = tmp_path_factory.mktemp("cgmd_train_data")
    info = _build_dataset(root)
    info["root"] = root
    return info


FAMILIES = ["setcover", "conflict"]


def tiny_config(**train_overrides) -> ExperimentConfig:
    """The reference config shrunk to a CPU unit test (9k parameters, 30 steps)."""
    cfg = reference_config()
    cfg.model = cfg.model.replace(hidden=16, layers=2, head_hidden=16)
    kw = dict(steps=30, warmup_steps=5, val_every=15, val_instances=4, val_budget_s=0.5, lr=1e-2,
              device="cpu", max_batch_instances=4, batch_nnz_cap=10_000, seed=0)
    kw.update(train_overrides)
    cfg.train = cfg.train.replace(**kw)
    cfg.validate()
    return cfg


@pytest.fixture(scope="module", autouse=True)
def _test_environment():
    """One torch thread: these graphs have ~30 variables, so on a many-core machine torch's per-op
    thread dispatch costs far more than the arithmetic. The previous value is restored."""
    n_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(n_threads)


@pytest.fixture(scope="module")
def trained(data, tmp_path_factory):
    """One 30-step training run, shared by the checkpoint / log tests."""
    out = tmp_path_factory.mktemp("cgmd_train_run")
    cfg = tiny_config()
    result = train(cfg, data["root"], FAMILIES, out, prefetch=0, log_every=1000)
    return {"cfg": cfg, "out": Path(out), "result": result}


# ---------------------------------------------------------------------------
# pure helpers (no data)
# ---------------------------------------------------------------------------
def test_lr_schedule_warms_up_then_decays_to_the_floor():
    base, steps, warm = 1e-3, 100, 10
    lrs = [lr_at(s, base, steps, warm) for s in range(steps)]
    assert lrs[0] == pytest.approx(base / warm)
    assert lrs[warm - 1] == pytest.approx(base)
    assert all(lrs[i] >= lrs[i + 1] - 1e-15 for i in range(warm - 1, steps - 1)), "not monotone after warmup"
    assert lrs[-1] == pytest.approx(0.1 * base, rel=1e-9)
    assert all(v > 0 for v in lrs)
    assert lr_at(0, base, 5, 10) == pytest.approx(base / 10)          # steps <= warmup: pure warmup


def test_lr_final_sets_the_end_of_the_cosine_and_is_hash_neutral_at_its_default(data, tmp_path):
    """TrainConfig.lr_final: negative = 0.1 x lr (the default, hash-neutral). 0 decays to zero. == lr is constant
    after the warm-up. Validated <= lr. A run records it in run_meta and follows the schedule."""
    base, steps, warm = 1e-3, 100, 10
    const = [lr_at(s, base, steps, warm, 1.0) for s in range(warm - 1, steps)]
    assert all(v == pytest.approx(base) for v in const)
    to_zero = [lr_at(s, base, steps, warm, 0.0) for s in range(steps)]
    assert to_zero[-1] == pytest.approx(0.0, abs=1e-18) and all(v > 0 for v in to_zero[:-1])
    cfg = tiny_config()
    assert cfg.train.lr_final == -1.0 and "lr_final" not in cfg.hash_dict()["train"]
    assert tiny_config(lr_final=3e-5).config_hash() != cfg.config_hash()
    with pytest.raises(AssertionError):
        tiny_config(lr_final=0.5)                                    # above train.lr (1e-2 in tiny_config)
    run = tiny_config(steps=6, warmup_steps=1, val_every=6, lr_final=1e-2)       # constant after the warm-up
    train(run, data["root"], FAMILIES, tmp_path / "const", prefetch=0, log_every=1)
    lrs = [json.loads(line)["lr"] for line in (tmp_path / "const" / "train_log.jsonl").read_text().splitlines()
           if json.loads(line).get("kind") == "train"]
    assert lrs and all(v == pytest.approx(1e-2) for v in lrs)
    assert json.loads((tmp_path / "const" / "run_meta.json").read_text())["lr_final"] == 1e-2
    run = tiny_config(steps=6, warmup_steps=1, val_every=6, lr_final=1e-3)          # 0 < lr_final < lr
    train(run, data["root"], FAMILIES, tmp_path / "mid", prefetch=0, log_every=1)
    lrs = [json.loads(line)["lr"] for line in (tmp_path / "mid" / "train_log.jsonl").read_text().splitlines()
           if json.loads(line).get("kind") == "train"]
    assert lrs[0] == pytest.approx(1e-2) and lrs[-1] == pytest.approx(1e-3)
    assert all(a >= b - 1e-15 for a, b in zip(lrs, lrs[1:]))                       # monotone after the warm-up


def test_val_levels_are_the_documented_quarters():
    assert val_levels(64) == [16, 32, 48, 64]
    assert val_levels(8) == [2, 4, 6, 8]
    assert val_levels(2) == [1, 2]                                    # collapsed but never 0 or > K
    assert all(1 <= k <= 3 for k in val_levels(3))


def test_resolve_device_cpu_and_cuda_guard():
    assert resolve_device("cpu").type == "cpu"
    assert resolve_device("auto").type in ("cpu", "cuda")
    if not torch.cuda.is_available():
        with pytest.raises(RuntimeError):
            resolve_device("cuda")


def test_selection_key_prefers_nll_then_train_loss():
    nll_a = {"nll": {"nll_per_token": 0.01}, "train_loss_window": 9.0}
    nll_b = {"nll": {"nll_per_token": 0.02}, "train_loss_window": 0.1}
    train_only = {"nll": None, "train_loss_window": 0.2}
    nan_nll = {"nll": {"nll_per_token": float("nan")}, "train_loss_window": 0.3}
    assert SELECTION_METRICS[selection_key(nll_a)[0]] == "nll"
    assert SELECTION_METRICS[selection_key(train_only)[0]] == "train"
    assert SELECTION_METRICS[selection_key(nan_nll)[0]] == "train"
    assert selection_key(nll_a) < selection_key(nll_b) < selection_key(train_only) < selection_key(nan_nll)


# ---------------------------------------------------------------------------
# dataset / sampling
# ---------------------------------------------------------------------------
def test_dataset_fixture_is_usable(data):
    assert len(data["train"]) == 4 and len(data["val"]) == 2
    sizes = data["pool_sizes"]
    big = sizes[data["big_pool"]]
    others = [v for k, v in sizes.items() if k != data["big_pool"] and k.startswith("setcover")]
    assert big >= 3 * max(others), f"the big pool ({big}) is not 3x the others ({others})"
    store = InstanceStore(data["root"], FAMILIES, "train", reference_config().model.feature_config())
    assert len(store) == 4
    for rec in store.build_all():
        assert rec.n_tok > 0 and rec.n_members >= 2
        assert rec.weights.shape == (rec.n_members,) and rec.weights.sum() == pytest.approx(1.0)
        assert rec.n_dropped == 0, "a hand-made pool member failed verification"
        assert rec.lp is not None and rec.lp_seconds > 0.0, "the root LP must be solved and timed once"


def test_instance_sampling_is_uniform_regardless_of_pool_size(data):
    cfg = tiny_config()
    feat = cfg.model.feature_config()
    store = InstanceStore(data["root"], FAMILIES, "train", feat)
    store.build_all()
    sampler = TrainSampler(store, cfg, feat, seed=12345)
    n_draws = 2000
    counts = np.bincount([sampler.sample_instance() for _ in range(n_draws)], minlength=len(store))
    expected = n_draws / len(store)
    assert counts.sum() == n_draws
    assert np.all(np.abs(counts - expected) < 0.2 * expected), f"not instance-uniform: {counts}"
    big = [i for i, e in enumerate(store.entries) if e.name == data["big_pool"]][0]
    assert abs(counts[big] - expected) < 0.2 * expected, "the 3x pool changed the instance frequency"

    # the same holds for the realised batch composition (no draw is silently discarded)
    sampler2 = TrainSampler(store, cfg, feat, seed=999)
    ids = np.concatenate([sampler2.next_batch().instance_ids for _ in range(500)])
    batch_counts = np.bincount(ids, minlength=len(store))
    assert batch_counts.sum() == len(ids)
    assert np.all(np.abs(batch_counts - len(ids) / len(store)) < 0.2 * len(ids) / len(store))


def test_epoch_order_draws_every_instance_exactly_once_per_epoch(data):
    """train.instance_order "epoch": each epoch a fresh seeded permutation of the alive entries."""
    cfg = tiny_config(instance_order="epoch")
    feat = cfg.model.feature_config()
    store = InstanceStore(data["root"], FAMILIES, "train", feat)
    store.build_all()
    n = len(store)

    def epochs_of(sampler, k=30):
        return [[sampler.sample_instance() for _ in range(n)] for _ in range(k)]
    sampler = TrainSampler(store, cfg, feat, seed=12345)
    epochs = epochs_of(sampler)
    assert all(sorted(e) == list(range(n)) for e in epochs), "an epoch is not a permutation of the store"
    assert sampler.epochs_started == 30
    assert len({tuple(e) for e in epochs}) > 1, "the order must be reshuffled every epoch"
    assert epochs_of(TrainSampler(store, cfg, feat, seed=12345)) == epochs           # seeded
    assert epochs_of(TrainSampler(store, cfg, feat, seed=999)) != epochs
    # through the batches: every draw used once, in order, and a batch may span two epochs (3 graphs, 4 instances)
    s3 = TrainSampler(store, tiny_config(instance_order="epoch", max_batch_instances=3), feat, seed=5)
    ids = np.concatenate([s3.next_batch().instance_ids for _ in range(4)])                # 12 draws = 3 epochs
    assert ids.size == 3 * n
    assert all(sorted(ids[k * n:(k + 1) * n].tolist()) == list(range(n)) for k in range(3))
    with pytest.raises(AssertionError):
        tiny_config(instance_order="shuffled")
    bad = tiny_config()
    bad.train = bad.train.replace(instance_order="shuffled")
    with pytest.raises(ValueError):
        TrainSampler(store, bad, feat, seed=0)


def test_epoch_order_skips_an_unusable_entry_and_leaves_it_out_of_later_epochs(data, monkeypatch):
    cfg = tiny_config(instance_order="epoch", max_batch_instances=1)
    feat = cfg.model.feature_config()
    store = InstanceStore(data["root"], FAMILIES, "train", feat)
    store.build_all()
    n, bad = len(store), 2
    real_get = store.get
    bad_calls = []

    def get(i):                                     # entry `bad` fails as an unusable record does (marked dead)
        if int(i) == bad:
            bad_calls.append(i)
            store._alive[bad] = False
            raise DataError("unusable (test)")
        return real_get(i)
    monkeypatch.setattr(store, "get", get)
    sampler = TrainSampler(store, cfg, feat, seed=1)
    ids = [int(sampler.next_batch().instance_ids[0]) for _ in range(5 * (n - 1))]
    good = [i for i in range(n) if i != bad]
    assert bad not in ids
    assert all(sorted(ids[k * (n - 1):(k + 1) * (n - 1)]) == good for k in range(5))
    # left out of the later epochs' permutations
    assert len(bad_calls) == 1 and sampler._perm.size == n - 1 and sampler.epochs_started == 5


def test_epoch_order_holds_when_the_nonzero_cap_binds(data):
    """A capped batch closes early and its overflowing draw opens the next batch (possibly in the next epoch): the
    draws, in order, still split into permutations of the store."""
    feat = tiny_config().model.feature_config()
    store = InstanceStore(data["root"], FAMILIES, "train", feat)
    nnz = sorted(rec.nnz for rec in store.build_all())
    cap = nnz[-1] + nnz[0] - 1                       # the largest graph fits alone and overflows with the smallest
    cfg = tiny_config(instance_order="epoch", max_batch_instances=3, batch_nnz_cap=cap)
    sampler = TrainSampler(store, cfg, feat, seed=11)
    batches = [sampler.next_batch() for _ in range(40)]
    sizes = [b.n_graphs for b in batches]
    assert min(sizes) < 3, "the cap never bound"
    assert all(b.nnz <= cap or b.n_graphs == 1 for b in batches)
    ids = np.concatenate([b.instance_ids for b in batches])
    n = len(store)
    assert ids.size >= 3 * n
    assert all(sorted(ids[k * n:(k + 1) * n].tolist()) == list(range(n)) for k in range(ids.size // n))


def test_the_default_order_is_iid_hash_neutral_and_keeps_the_run_meta_keys(trained):
    base = tiny_config()
    assert base.train.instance_order == "iid" and "instance_order" not in base.hash_dict()["train"]
    assert tiny_config(instance_order="epoch").config_hash() != base.config_hash()
    assert "instance_order" not in json.loads((trained["out"] / "run_meta.json").read_text())
    res = json.loads((trained["out"] / "result.json").read_text())
    assert res["visits"]["instance_order"] == "iid" and res["visits"]["n_instances"] == 4
    assert res["visits"]["total"] == res["sampler"]["n_graphs"] > 0          # prefetch 0: every drawn graph trained
    per = res["visits"]["per_instance"]
    assert len(per) == 4 and sum(per) == res["visits"]["total"]
    assert (min(per), max(per)) == (res["visits"]["per_instance_min"], res["visits"]["per_instance_max"])


def test_training_in_epochs_records_exact_visits_with_or_without_prefetch(data, tmp_path):
    cfg = tiny_config(instance_order="epoch", steps=6, warmup_steps=1, val_every=6, max_batch_instances=2)
    runs = {p: train(cfg, data["root"], FAMILIES, tmp_path / f"p{p}", prefetch=p, log_every=1000) for p in (0, 2)}
    assert runs[0].losses == runs[2].losses, "the prefetcher must not change the batch sequence"
    for p in (0, 2):
        res = json.loads((tmp_path / f"p{p}" / "result.json").read_text())
        assert res["steps_done"] == 6
        assert res["visits"] == {"instance_order": "epoch", "total": 12, "n_instances": 4, "n_unusable": 0,
                                 "per_instance_min": 3, "per_instance_max": 3,
                                 "per_instance": [3, 3, 3, 3]}                                   # 3 exact epochs
        assert json.loads((tmp_path / f"p{p}" / "run_meta.json").read_text())["instance_order"] == "epoch"


def test_quality_weights_prefer_the_better_pool_member(data):
    cfg = tiny_config()
    feat = cfg.model.feature_config()
    store = InstanceStore(data["root"], FAMILIES, "train", feat)
    rec = next(r for r in store.build_all() if r.entry.name == data["big_pool"])
    w = rec.weights
    assert np.allclose(w, quality_weights(rec.pool.objs, cfg.train.pool_rho, cfg.train.pool_beta))
    best, worst = int(np.argmin(rec.pool.objs)), int(np.argmax(rec.pool.objs))
    assert best == rec.best_index
    assert w[best] > w[worst], "the cheaper solution must be more likely"
    assert w[best] == w.max()
    sampler = TrainSampler(store, cfg, feat, seed=7)
    drawn = np.bincount([sampler.sample_member(rec) for _ in range(2000)], minlength=rec.n_members)
    assert drawn[best] > drawn[worst]
    assert drawn.min() > 0, "rho = 0.2 keeps every member reachable"


def test_levels_cover_the_grid_and_masks_follow_them(data):
    cfg = tiny_config()
    feat = cfg.model.feature_config()
    store = InstanceStore(data["root"], FAMILIES, "train", feat)
    store.build_all()
    sampler = TrainSampler(store, cfg, feat, seed=3)
    K = cfg.diffusion.K
    levels, fracs = [], []
    for _ in range(64):
        b = sampler.next_batch()
        levels.append(b.levels)
        fracs.append(b.n_masked / b.n_tok)
        assert set(np.unique(np.ceil(4 * b.levels / K))) <= {1, 2, 3, 4}
        assert len(set(np.ceil(4 * b.levels / K).tolist())) == b.n_graphs, "stratified: one level per quarter"
    lv = np.concatenate(levels)
    fr = np.concatenate(fracs)
    assert lv.min() >= 1 and lv.max() <= K
    quarters = np.bincount(np.clip((4 * (lv - 1)) // K, 0, 3), minlength=4)
    assert np.all(quarters > 0), f"levels do not cover the grid: {quarters}"
    assert abs(quarters.max() - quarters.min()) <= 1, "stratified sampling must balance the quarters"
    assert np.corrcoef(lv, fr)[0, 1] > 0.8, "the mask fraction must follow the level"
    assert fr.max() == pytest.approx(1.0), "level K masks everything"


# ---------------------------------------------------------------------------
# training
# ---------------------------------------------------------------------------
def test_train_runs_and_the_loss_decreases_on_average(trained):
    res = trained["result"]
    assert res.steps_done == 30
    losses = np.asarray(res.losses, dtype=float)
    assert losses.shape == (30,)
    assert np.all(np.isfinite(losses)), "a non-finite training loss is a bug"
    assert np.all(losses >= 0.0)
    assert losses[-5:].mean() < losses[:5].mean(), f"loss did not decrease: {losses[:5]} -> {losses[-5:]}"
    assert res.config_hash == trained["cfg"].config_hash()
    assert res.n_train_instances == 4 and res.n_val_instances == 2


def test_training_actually_learns_on_held_out_examples(data, trained):
    """The trained weights beat the (deterministic) initialisation on fixed examples."""
    cfg = trained["cfg"]
    feat = cfg.model.feature_config()
    store = InstanceStore(data["root"], FAMILIES, "val", feat)
    examples = validation_examples(store.build_all(), cfg, feat, seed=4321)
    fresh = make_model(cfg, feat, cfg.train.seed)
    trained_model, _, _, _ = load_checkpoint(trained["out"] / "last.pt", CPU)
    before = evaluate_nll(fresh, examples, CPU, 10_000, 4)["nll_per_token"]
    after = evaluate_nll(trained_model, examples, CPU, 10_000, 4)["nll_per_token"]
    assert np.isfinite(before) and np.isfinite(after)
    assert after < before, f"no learning: {before} -> {after}"


def test_logs_are_written(trained):
    out = trained["out"]
    for name in ("train_log.jsonl", "train_log.csv", "val_log.csv", "config.yaml", "run_meta.json", "result.json"):
        assert (out / name).exists() and (out / name).stat().st_size > 0, name
    kinds = [json.loads(line)["kind"] for line in (out / "train_log.jsonl").read_text().splitlines()]
    assert kinds.count("val") == 2, "validation runs every val_every steps and at the end"
    assert kinds.count("train") >= 1
    header = (out / "val_log.csv").read_text().splitlines()[0].split(",")
    assert {"step", "nll_per_token", "selection_metric", "is_best"} <= set(header)
    meta = json.loads((out / "run_meta.json").read_text())
    assert meta["config_hash"] == trained["cfg"].config_hash()
    assert meta["feature_widths"] == json.loads((out / "result.json").read_text()).get(
        "feature_widths", meta["feature_widths"])


def test_checkpoints_exist_and_round_trip(trained):
    out, cfg = trained["out"], trained["cfg"]
    for name in ("best.pt", "last.pt"):
        path = out / name
        assert path.exists(), name
        model, ckpt_cfg, feat_cfg, meta = load_checkpoint(path, CPU)
        assert meta["config_hash"] == cfg.config_hash() == ckpt_cfg.config_hash()
        assert ckpt_cfg.to_dict() == cfg.to_dict()
        assert feat_cfg == cfg.model.feature_config()
        assert meta["feature_widths"] == {"F_var": model.cfg.F_var, "F_con": model.cfg.F_con,
                                          "F_edge": model.cfg.F_edge, "F_cand": model.cfg.F_cand,
                                          "F_global": model.cfg.F_global}
        assert 1 <= meta["step"] <= cfg.train.steps
        assert meta["seed"] == cfg.train.seed and meta["wall_s"] > 0.0
        assert meta["validation"] is not None and meta["validation"]["kind"] == "val"
        assert not model.training, "load_checkpoint returns the model in eval mode"
    assert load_checkpoint(out / "last.pt", CPU)[3]["step"] == trained["result"].steps_done


def test_checkpoint_reproduces_log_probs_on_a_fixed_batch(data, trained):
    cfg = trained["cfg"]
    feat = cfg.model.feature_config()
    store = InstanceStore(data["root"], FAMILIES, "val", feat)
    examples = validation_examples(store.build_all(), cfg, feat, seed=17)
    batch = GraphBatch.collate([e["graph"] for e in examples[:4]], CPU)
    a, _, _, _ = load_checkpoint(trained["out"] / "last.pt", CPU)
    b, _, _, _ = load_checkpoint(trained["out"] / "last.pt", CPU)
    with torch.no_grad():
        lp_a, lp_b = a.log_probs(batch), b.log_probs(batch)
    assert torch.equal(lp_a, lp_b), "a checkpoint round trip must be bit-exact"
    counts = torch.bincount(batch.cand_tok, minlength=batch.N_tok)
    mass = torch.zeros(batch.N_tok, dtype=torch.float64).index_add_(0, batch.cand_tok, lp_a.exp().double())
    assert torch.allclose(mass[counts > 0], torch.ones_like(mass[counts > 0]), atol=1e-5)
    assert torch.isfinite(Denoiser.masked_nll(lp_a, batch))


def test_validation_nll_is_finite_and_deterministic(data, trained):
    cfg = trained["cfg"]
    feat = cfg.model.feature_config()
    store = InstanceStore(data["root"], FAMILIES, "val", feat)
    records = store.build_all()
    ex1 = validation_examples(records, cfg, feat, seed=5)
    ex2 = validation_examples(records, cfg, feat, seed=5)
    assert [e["level"] for e in ex1] == [e["level"] for e in ex2] == val_levels(cfg.diffusion.K) * len(records)
    assert all(np.array_equal(a["graph"]["tok_masked"], b["graph"]["tok_masked"]) for a, b in zip(ex1, ex2))
    model, _, _, _ = load_checkpoint(trained["out"] / "last.pt", CPU)
    first = evaluate_nll(model, ex1, CPU, 10_000, 4)
    second = evaluate_nll(model, ex2, CPU, 10_000, 4)
    assert np.isfinite(first["nll_per_token"]) and first["nll_per_token"] >= 0.0
    assert np.isfinite(first["loss_per_graph"])
    assert first["nll_per_token"] == second["nll_per_token"]
    assert first["per_level"] == second["per_level"]
    assert sorted(first["per_level"]) == val_levels(cfg.diffusion.K)
    assert first["n_graphs"] == len(records) * len(val_levels(cfg.diffusion.K))
    assert first["n_instances"] == len(records)
    assert model.training is False, "evaluate_nll restores the model's mode"


def test_training_without_a_validation_split_still_checkpoints(data, tmp_path):
    """`val_instances <= 0` / `val_every <= 0`: one validation at the last step, selection on loss."""
    cfg = tiny_config(steps=4, warmup_steps=1, val_every=0, val_instances=0)
    result = train(cfg, data["root"], FAMILIES, tmp_path / "noval", prefetch=0, log_every=1000)
    assert result.steps_done == 4 and result.n_val_instances == 0
    assert (tmp_path / "noval" / "best.pt").exists() and (tmp_path / "noval" / "last.pt").exists()
    assert result.last_record["selection"] == "train"
    assert result.last_record["nll"] is None
    kinds = [json.loads(l)["kind"] for l in (tmp_path / "noval" / "train_log.jsonl").read_text().splitlines()]
    assert kinds.count("val") == 1, "exactly one validation, at the last step"


def test_last_checkpoint_survives_a_crashing_run(data, tmp_path, monkeypatch):
    """An interrupted run still leaves `last.pt` with the weights reached so far."""
    cfg = tiny_config(steps=6, warmup_steps=1, val_every=100)
    real = train_mod.GraphBatch.collate
    calls = {"n": 0}

    def exploding(graphs, device="cpu"):
        calls["n"] += 1
        if calls["n"] > 3:
            raise RuntimeError("simulated CUDA failure")
        return real(graphs, device)

    monkeypatch.setattr(train_mod.GraphBatch, "collate", staticmethod(exploding))
    out = tmp_path / "crash"
    with pytest.raises(RuntimeError, match="simulated CUDA failure"):
        train(cfg, data["root"], FAMILIES, out, prefetch=0, log_every=1000)
    monkeypatch.undo()
    assert (out / "last.pt").exists()
    model, _, _, meta = load_checkpoint(out / "last.pt", CPU)
    assert meta["step"] == 3, "last.pt holds the steps that did complete"


def test_prefetched_and_synchronous_runs_are_identical(data, tmp_path):
    cfg = tiny_config(steps=8, warmup_steps=2, val_every=8)
    a = train(cfg, data["root"], FAMILIES, tmp_path / "sync", prefetch=0, log_every=1000)
    b = train(cfg, data["root"], FAMILIES, tmp_path / "pref", prefetch=2, log_every=1000)
    assert a.losses == b.losses, "the prefetcher must not change the batch sequence"
    assert a.config_hash == b.config_hash


# ---------------------------------------------------------------------------
# gradient checkpointing (TrainConfig.grad_checkpoint)
# ---------------------------------------------------------------------------
def _loss_and_grads(model, gb, checkpointed: bool, seed: int = 0):
    model.encoder.grad_checkpoint = checkpointed
    model.train()
    model.zero_grad(set_to_none=True)
    torch.manual_seed(seed)                               # the dropout masks
    loss = Denoiser.masked_nll(model.log_probs(gb), gb)
    loss.backward()
    return loss.detach().clone(), {n: p.grad.detach().clone() for n, p in model.named_parameters()}


@pytest.mark.parametrize("dropout", [0.0, 0.2])
def test_grad_checkpoint_gives_the_same_loss_and_gradients(data, dropout):
    cfg = tiny_config()
    cfg.model = cfg.model.replace(dropout=dropout)
    feat = cfg.model.feature_config()
    sampler = TrainSampler(InstanceStore(data["root"], FAMILIES, "train", feat, 0.2, 2.0, required=True),
                           cfg, feat, np.random.SeedSequence(3))
    gb = GraphBatch.collate(sampler.next_batch().graphs, CPU)
    model = make_model(cfg, feat, 0)
    l0, g0 = _loss_and_grads(model, gb, checkpointed=False)
    l1, g1 = _loss_and_grads(model, gb, checkpointed=True)
    assert torch.isfinite(l0) and float(l0) > 0
    assert torch.allclose(l0, l1, rtol=1e-5, atol=0.0)
    assert g0.keys() == g1.keys()
    for n in g0:
        assert torch.allclose(g0[n], g1[n], rtol=1e-5, atol=1e-7), n
    assert any(float(g.abs().sum()) > 0 for n, g in g0.items() if n.startswith("encoder.v2c"))


def test_grad_checkpoint_is_used_only_in_training_with_gradients(monkeypatch):
    from cgmde.model import gnn
    calls = []
    real = gnn.checkpoint

    def spy(*a, **kw):
        calls.append(kw)
        return real(*a, **kw)
    monkeypatch.setattr(gnn, "checkpoint", spy)
    cfg = tiny_config()
    feat = cfg.model.feature_config()
    model = make_model(cfg, feat, 0)
    model.encoder.grad_checkpoint = True
    g = {"var_feat": np.ones((3, model.cfg.F_var), np.float32), "con_feat": np.ones((2, model.cfg.F_con), np.float32),
         "edge_var": np.array([0, 1, 2]), "edge_con": np.array([0, 1, 1]),
         "edge_feat": np.ones((3, model.cfg.F_edge), np.float32)}
    args = [torch.as_tensor(g[k]) for k in ("var_feat", "con_feat", "edge_var", "edge_con", "edge_feat")]
    model.eval()
    model.encoder(*args)
    with torch.no_grad():
        model.train()
        model.encoder(*args)
    assert calls == [], "inference (eval mode or no_grad) must never checkpoint"
    model.train()
    model.encoder(*args)
    assert len(calls) == 2 * cfg.model.layers
    assert all(kw["use_reentrant"] is False and kw["preserve_rng_state"] is True for kw in calls)
    assert "grad_checkpoint" not in model.state_dict() and "grad_checkpoint" not in model.cfg.to_dict()


def test_grad_checkpoint_is_hash_neutral_at_its_default(tmp_path):
    from cgmde.train.train import save_checkpoint
    base = tiny_config()
    d = base.to_dict()
    assert d["train"]["grad_checkpoint"] is False
    assert "grad_checkpoint" not in base.hash_dict()["train"]
    on = base.replace(train=base.train.replace(grad_checkpoint=True))
    assert on.config_hash() != base.config_hash()
    # an old checkpoint (no such field stored) and checkpoints saved with either value all load
    feat = base.model.feature_config()
    model = make_model(base, feat, 0)
    for name, cfg in (("off.pt", base), ("on.pt", on)):
        save_checkpoint(tmp_path / name, model, cfg, feat, 1, 0, 0.0, 0.0, None)
        _, back, _, meta = load_checkpoint(tmp_path / name, CPU)
        assert back.train.grad_checkpoint == cfg.train.grad_checkpoint
        assert meta["config_hash"] == cfg.config_hash() == back.config_hash()
    payload = torch.load(tmp_path / "off.pt", weights_only=True)
    del payload["experiment_config"]["train"]["grad_checkpoint"]
    torch.save(payload, tmp_path / "old.pt")
    _, back, _, meta = load_checkpoint(tmp_path / "old.pt", CPU)
    assert back.train.grad_checkpoint is False and back.config_hash() == base.config_hash()


def test_train_with_grad_checkpoint_matches_the_plain_run(data, tmp_path):
    cfg = tiny_config(steps=4, warmup_steps=1, val_every=4)
    a = train(cfg, data["root"], FAMILIES, tmp_path / "plain", prefetch=0, log_every=1000)
    on = cfg.replace(train=cfg.train.replace(grad_checkpoint=True))
    b = train(on, data["root"], FAMILIES, tmp_path / "ckpt", prefetch=0, log_every=1000)
    assert np.allclose(a.losses, b.losses, rtol=1e-5, atol=0.0)
    assert b.config_hash == on.config_hash() != a.config_hash


def test_ema_is_hash_neutral_at_its_default_and_validated():
    base = tiny_config()
    assert base.train.ema_frac == 0.0 and "ema_frac" not in base.hash_dict()["train"]
    on = base.replace(train=base.train.replace(ema_frac=0.05))
    assert on.config_hash() != base.config_hash()


def test_ema_shadow_leaves_the_raw_training_unchanged(data, tmp_path):
    """train.ema_frac > 0 writes last_ema.pt (a loadable checkpoint whose weights are the running average) and
    leaves the raw trajectory, last.pt and best.pt bit-identical to the run without EMA."""
    cfg = tiny_config(steps=12, warmup_steps=2, val_every=6)
    a = train(cfg, data["root"], FAMILIES, tmp_path / "plain", prefetch=0, log_every=1000)
    on = cfg.replace(train=cfg.train.replace(ema_frac=0.5))
    b = train(on, data["root"], FAMILIES, tmp_path / "ema", prefetch=0, log_every=1000)
    assert a.losses == b.losses
    assert not (tmp_path / "plain" / "last_ema.pt").exists()
    for name in ("last.pt", "best.pt"):
        ma, _, _, _ = load_checkpoint(tmp_path / "plain" / name, CPU)
        mb, _, _, _ = load_checkpoint(tmp_path / "ema" / name, CPU)
        for (ka, va), (kb, vb) in zip(ma.state_dict().items(), mb.state_dict().items()):
            assert ka == kb and torch.equal(va, vb), (name, ka)
    me, cfg_e, _, meta_e = load_checkpoint(tmp_path / "ema" / "last_ema.pt", CPU)
    mr, _, _, _ = load_checkpoint(tmp_path / "ema" / "last.pt", CPU)
    assert cfg_e.config_hash() == on.config_hash()
    diff = sum(float((pe - pr).abs().sum()) for pe, pr in zip(me.parameters(), mr.parameters()))
    assert diff > 0.0, "the EMA weights must differ from the raw weights after 12 steps"
    meta_run = json.loads((tmp_path / "ema" / "run_meta.json").read_text())
    assert meta_run["ema"]["ema_frac"] == 0.5 and meta_run["ema"]["checkpoint"] == "last_ema.pt"
    recs = [json.loads(line) for line in (tmp_path / "ema" / "train_log.jsonl").read_text().splitlines() if line]
    vals = [r for r in recs if r.get("kind") == "val"]
    assert vals and all(r.get("nll_ema") is not None for r in vals)


#: The keys `train()` writes to run_meta.json for a run with every optional switch off, in order.
_RUN_META_KEYS = ["config_hash", "seed", "device", "families", "dataset_root", "max_instances", "steps",
                  "warmup_steps", "n_params", "feature_widths", "denoiser_config", "n_train_instances",
                  "n_val_instances", "torch_version", "started"]


@pytest.mark.parametrize("bad", [-1.0, float("nan")])
def test_negative_or_nan_val_budget_is_rejected(bad):
    cfg = reference_config()
    cfg.train = cfg.train.replace(val_budget_s=bad)
    with pytest.raises(AssertionError, match="val_budget_s"):
        cfg.validate()


def test_run_meta_keys(trained):
    assert list(json.loads((trained["out"] / "run_meta.json").read_text())) == _RUN_META_KEYS


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def test_cli_runs_end_to_end(data, tmp_path):
    cfg = tiny_config(steps=10, warmup_steps=2, val_every=10, seed=5)
    cfg_path = tmp_path / "cfg.yaml"
    cfg.save_yaml(str(cfg_path))
    out = tmp_path / "cli_run"
    cmd = [sys.executable, str(REPO / "scripts" / "train.py"), "--config", str(cfg_path),
           "--data", str(data["root"]), "--families", *FAMILIES, "--out", str(out),
           "--device", "cpu", "--steps", "10", "--seed", "1", "--val-every", "10",
           "--max-instances", "3", "--threads", "1", "--prefetch", "0", "--quiet"]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=300, cwd=str(REPO))
    assert proc.returncode == 0, f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
    summary = json.loads(proc.stdout.strip().splitlines()[-1])
    assert summary["steps_done"] == 10
    assert Path(summary["best_path"]).exists() and Path(summary["last_path"]).exists()

    expected = cfg.replace(train=cfg.train.replace(seed=1))          # --steps/--val-every already match
    assert summary["config_hash"] == expected.config_hash(), "overrides must be applied and re-hashed"
    assert summary["config_hash"] != cfg.config_hash()
    model, ckpt_cfg, _, meta = load_checkpoint(out / "last.pt", CPU)
    assert ckpt_cfg.train.seed == 1 and ckpt_cfg.train.device == "cpu"
    assert meta["config_hash"] == summary["config_hash"]
    assert meta["extra"]["max_instances"] == 3
    assert json.loads((out / "run_meta.json").read_text())["n_train_instances"] == 3


def _cli_module():
    """Import `scripts/train.py` as a module (it is a script outside the package)."""
    import importlib.util
    spec = importlib.util.spec_from_file_location("cgmd_scripts_train", REPO / "scripts" / "train.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_cli_config_and_overrides(tmp_path):
    cli = _cli_module()
    assert cli.load_config(str(REPO / "configs" / "c2.yaml")).config_hash() == "fbab636c47e8"
    path = tmp_path / "c.yaml"
    tiny_config().save_yaml(str(path))
    assert cli.load_config(str(path)).config_hash() == tiny_config().config_hash()
    with pytest.raises(FileNotFoundError):
        cli.load_config(str(tmp_path / "missing.yaml"))

    import argparse
    base = tiny_config()
    args = argparse.Namespace(device="cuda", seed=7, steps=None, val_every=None)
    new, over = cli.apply_overrides(base, args)
    assert over == {"device": "cuda", "seed": 7}
    assert new.train.device == "cuda" and new.train.seed == 7
    assert new.config_hash() != base.config_hash()
    assert base.train.device == "cpu" and base.train.seed == 0, "the original config must not be modified"
    same, none = cli.apply_overrides(base, argparse.Namespace(device=None, seed=None, steps=None, val_every=None))
    assert none == {} and same.config_hash() == base.config_hash() and same is not base
    gc, over = cli.apply_overrides(base, argparse.Namespace(device=None, seed=None, steps=None, val_every=None,
                                                            grad_checkpoint=True))
    assert over == {"grad_checkpoint": True} and gc.train.grad_checkpoint is True


def test_cli_rejects_an_unknown_config(tmp_path):
    cmd = [sys.executable, str(REPO / "scripts" / "train.py"), "--config", str(tmp_path / "nope.yaml"),
           "--data", str(tmp_path), "--families", "setcover", "--out", str(tmp_path / "o")]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=120, cwd=str(REPO))
    assert proc.returncode != 0
    assert "is not an existing file" in (proc.stderr + proc.stdout)
