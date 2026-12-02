# CGMD-IP

CGMD-IP uses masked discrete diffusion as a primal heuristic for integer programming. A masked state is a
partial assignment, so a graph denoiser conditions on the residual constraints created by its earlier
decisions. The sampler couples confidence-ordered reveals with bound propagation, objective-based dual
fixing, residual-LP infeasibility checks and selective rollback, without mixed-integer solver calls inside
the base sampling chain.

This repository holds the sampler, its solver-assisted variants (+ CompleteSol and + TR), the training code,
the instance generators and the trained checkpoints.

## Install

Linux x86-64 with micromamba, mamba or conda. The environment is built at `env/` from the lock files in
`environment/` (Python 3.12, Ecole 0.8.2 on SCIP 10.0.3, PySCIPOpt 6.2.1, torch 2.11.0+cu128):

```bash
bash scripts/build_env.sh
env/bin/python scripts/check_env.py
```

Every command below runs from the repository root, with `python` standing for `env/bin/python`. On a
machine without a GPU, pass `--device cpu`.

## Checkpoints

`checkpoints/<family>_s<seed>.pt` are the trained denoisers for the four families (`setcover`, `facility`,
`indset`, `auction`) and the training seeds 0, 1 and 2, trained with `configs/c2.yaml`. The set cover
models also run the larger set cover instances SC(3000) and SC(4000).

## Data

The training and validation instances come with SCIP solution pools, harvested with 1 000 s of single-thread
SCIP per instance. The work is split into 40 shards, which can run in parallel, and then merged. The merged
manifest lists the instances in the order the checkpoints were trained on:

```bash
for F in setcover facility auction indset; do
  for k in $(seq 0 39); do
    python scripts/gen_data.py --family $F --preset zeng --dst data/ecole_l1k --n-train 800 --n-val 100 \
        --n-test 100 --splits train val --pool-size 50 --time-limit 1000 --perturb-rounds 4 --extra-seeds 2 \
        --shard $k --n-shards 40
  done
  python scripts/gen_data.py --merge --dst data/ecole_l1k --family $F --preset zeng
done
```

The test sets, without pools: set cover SC(2000), capacitated facility location (CF), combinatorial auctions (CA)
and independent set (IS) at the training sizes, and set cover SC(3000) and SC(4000):

```bash
python scripts/gen_test_sets.py --dst data/ecole_test --n-test 100
```

Reference objectives: single-thread SCIP for 600 s, then 3 600 s warm-started from the 600 s solutions. Both
runs take `--shard k --n-shards N` to split the instances over parallel jobs:

```bash
SPECS="--spec setcover_zeng:data/ecole_test --spec facility_zeng:data/ecole_test --spec auction_zeng:data/ecole_test \
  --spec indset_zeng:data/ecole_test --spec setcover_sc3000:data/ecole_test --spec setcover_sc4000:data/ecole_test"
python scripts/reference_scip.py $SPECS --split test --time-limit 600 --seed 0 --out results/refs/t600
python scripts/reference_scip.py $SPECS --split test --time-limit 3600 --seed 0 \
    --warm-vectors results/refs/t600_vectors --warm-refs 'results/refs/t600_shard*.jsonl' --out results/refs/t3600
```

## Training

```bash
for F in setcover_zeng facility_zeng indset_zeng auction_zeng; do
  for S in 0 1 2; do
    python scripts/train.py --config configs/c2.yaml --data data/ecole_l1k --families $F \
        --out runs/${F}_c2_s$S --device cuda --seed $S --log-every 200
  done
done
```

Each run writes `last_ema.pt`, the exponential moving average of the weights at the last step, which is the
checkpoint used for decoding.

## Sampling

The sampler is set by override strings on top of the configuration a checkpoint stores:

```bash
FROZEN="controller.lp_witness_min_fixed_frac=1.0 controller.proposal.block_cap_abs=1000000 \
controller.proposal.block_cap_frac=0.0 controller.proposal.reveal_policy=fixed_confidence \
controller.proposal.confidence=top_prob controller.proposal.n_levels=64 controller.proposal.temperature=0.5 \
controller.dual_fixing=true controller.proposal.admissible_filter=false"
ONELEVEL="${FROZEN/controller.proposal.n_levels=64/controller.proposal.n_levels=1}"
ONELEVEL_T01="${ONELEVEL/controller.proposal.temperature=0.5/controller.proposal.temperature=0.1}"
NODF="${FROZEN/controller.dual_fixing=true/controller.dual_fixing=false}"
NONET="$FROZEN controller.proposal.source=lp_residual"
```

CGMD-IP, 30 chains per test instance, decode seed 0, for the three seeds of a family. The example is set
cover. The other sets use `facility_zeng` with `checkpoints/facility_s*.pt`, `auction_zeng` with
`auction_s*.pt`, `indset_zeng` with `indset_s*.pt`, and `setcover_sc3000` / `setcover_sc4000` with the set
cover checkpoints:

```bash
python scripts/sample_chains.py --split test --allow-test \
    --spec setcover_zeng:data/ecole_test:checkpoints/setcover_s0.pt \
    --spec setcover_zeng:data/ecole_test:checkpoints/setcover_s1.pt \
    --spec setcover_zeng:data/ecole_test:checkpoints/setcover_s2.pt \
    --variant frozen $FROZEN --k 30 --seed 0 --per-sample-budget 3600 --device cuda --threads 1 \
    --save-vectors --save-drafts --out results/test/sc
```

The ablations add variants to the same command: `--variant onelevel $ONELEVEL` (one step, T = 0.5),
`--variant onelevel_t01 $ONELEVEL_T01` (one step, T = 0.1) and `--variant nodf $NODF` (no dual fixing). The
network-free control replaces the denoiser by the residual-LP prior and runs on the seed-0 checkpoints:
`--variant nonet $NONET`.

Sampling time per output for CGMD-IP, one step and no dual fixing: the first 20 test instances with the seed-0
checkpoint, each chain paying for its own forward passes (`seconds_per_sample` in every row):

```bash
python scripts/sample_chains.py --split test --allow-test \
    --spec setcover_zeng:data/ecole_test:checkpoints/setcover_s0.pt \
    --variant frozen $FROZEN --variant onelevel $ONELEVEL --variant nodf $NODF \
    --k 30 --seed 0 --per-sample-budget 3600 --max-instances 20 --independent-chains --device cuda --threads 1 \
    --out results/timing/sc
```

## CGMD-IP + CompleteSol

Each chain's output keeps a random 20 % of its values as a partial solution that SCIP completes within 1 s,
the CompleteSol step of Zeng et al. (2024). Every test set, facility location included, uses 20 %. Facility
location also runs at 10 % (`--coverage 0.1`), the value Zeng et al. state for that family:

```bash
python scripts/complete_sol.py --rows 'results/test/sc_shard*.jsonl' --spec setcover_zeng:data/ecole_test \
    --split test --allow-test --variant frozen --coverage 0.2 --time-limit 1 --seed 0 --threads 1 --drafts \
    --out results/test/sc_cs
```

## Gaps

The aggregate signed gap of every checkpoint and variant against the SCIP references, with the feasible
fraction and the time per output:

```bash
python scripts/paired_chains.py 'results/test/sc_shard*.jsonl' 'results/test/sc_cs_shard*.jsonl' \
    --gap signed --refs 'results/refs/t3600_shard*.jsonl'
```

Each checkpoint is one training seed. Report the mean and the standard deviation over the three seeds.

## CGMD-IP + TR

The chains run until one verified sample exists, within half of the budget. SCIP then searches a trust region
around that sample for the rest of a 1 000 s budget per instance. The region follows Predict-and-Search (Han
et al., 2023), and its size depends on the family:

```bash
REG_SC="tr.units=frac tr.k0=0.5 tr.k1=0.01 tr.delta=0"
REG_CA="tr.units=frac tr.k0=0.8 tr.k1=0.01 tr.delta=0.01"
REG_IS="tr.preset=IS"
python scripts/evaluate.py --data data/ecole_test --family setcover_sc3000 --split test --allow-test \
    --ckpt checkpoints/setcover_s0.pt --budgets 1000 --seeds 0 --train-seed 0 --device cuda \
    --warm-forward --charge-init --variant tr chain_trust_region $FROZEN tr.emphasis=default $REG_SC \
    --out results/tr/sc3000
```

`setcover_sc4000` uses `$REG_SC` with the set cover checkpoint, `auction_zeng` uses `$REG_CA` with
`checkpoints/auction_s0.pt` and `indset_zeng` uses `$REG_IS` with `checkpoints/indset_s0.pt`. Each row holds
the best verified objective within the budget (`objective`, minimization form). The gap of an instance is
`100 (objective - ref_new) / |ref_new|` in %, with `ref_new` from the 3 600 s reference rows. Report the mean
and the standard deviation of the gap over the instances with a verified objective, and the share of instances
that have one.

## Tests

```bash
python -m pytest tests/
```
