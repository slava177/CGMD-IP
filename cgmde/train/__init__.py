"""Training: data pipeline, training loop, checkpoints.

* :mod:`cgmde.train.data_loader` turns a dataset root into collate-ready single-graph
  dicts (instance-uniform sampling, quality-weighted pool members, stratified levels,
  independent masks, NELBO token weights, nonzero-capped batches).
* :mod:`cgmde.train.train` runs the loop, validates (masked NLL at fixed levels) and
  writes ``best.pt`` / ``last.pt`` (and ``last_ema.pt`` with an EMA) with JSONL and CSV
  logs.  ``scripts/train.py`` is the command-line entry point.

This package re-exports nothing: import the modules (``from cgmde.train.train import
train``), so that importing :mod:`cgmde.train` never pulls in ``torch``.  Nothing here
reads environment variables or global RNG state: every option is an explicit dataclass
config or keyword argument.
"""
