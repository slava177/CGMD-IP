"""Evaluation layer.

* `cgmde.eval.run`: K solver-free chains per instance (`decode_samples`) and the timed trust-region
  search around a chain sample (`evaluate_dataset`). It imports torch lazily.
* `cgmde.eval.vectors`: the sample-vector sidecars written by ``scripts/sample_chains.py``.
"""
