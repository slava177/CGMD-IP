"""CompleteSol as a solver: the partial-solution SCIP run and the kept subsets of a sample.

The settings follow Zeng et al. (2024), who complete partial samples with SCIP's completion heuristic:

* `CompleteSolSolver`: a `SCIPSolver` with two parameters added to the static settings,
  ``heuristics/completesol/maxunknownrate = 0.999`` and ``limits/maxorigsol = 1``, the values of
  Zeng et al.'s released code. PySCIPOpt 6.2.1 / SCIP 10 default to 0.85 and 10, and at 0.85 the
  completion heuristic silently skips a partial solution with more than 85 % unknowns, for example
  every partial solution that keeps 10 % of the variables. Use ONE solver per solve: with
  ``maxorigsol = 1`` a reused model keeps the previous partial solution in its original-solution
  storage and rejects the next one ("Cannot add partial solution to storage: limit reached").
* `subset`: the kept variable indices of sample ``j`` of an instance, ``int(coverage * n)`` of
  ``range(n)`` uniformly from ``default_rng([seed, crc32(name), j])``. These are common random
  numbers: every variant and checkpoint of an instance keeps the SAME subset of the same sample index.
"""
from __future__ import annotations

import zlib

import numpy as np

from ..solver.scip import SCIPSolver

#: Zeng et al.'s released settings. PySCIPOpt 6.2.1 defaults are 0.85 and 10.
MAXUNKNOWNRATE = 0.999
MAXORIGSOL = 1


class CompleteSolSolver(SCIPSolver):
    """`SCIPSolver` with the two CompleteSol parameters added to the static settings.

    Everything else (model, verification, status semantics) is `SCIPSolver`'s. Use one instance per
    solve: with ``limits/maxorigsol = 1`` a second partial solution on the same model is rejected.
    """

    def _apply_static_settings(self) -> None:
        super()._apply_static_settings()
        self._model.setParam("heuristics/completesol/maxunknownrate", MAXUNKNOWNRATE)
        self._model.setParam("limits/maxorigsol", MAXORIGSOL)

    def set_logfile(self, path: str | None) -> None:
        """Write SCIP's log to `path` (``None`` stops it). Console output stays hidden."""
        self._model.setLogfile(path)


def subset(seed: int, instance: str, j: int, n: int, coverage: float) -> np.ndarray:
    """The kept variable indices of sample `j`: ``int(coverage * n)`` of ``range(n)``, uniformly,
    from ``default_rng([seed, crc32(instance), j])`` (independent of variant and checkpoint)."""
    rng = np.random.default_rng([int(seed), zlib.crc32(str(instance).encode()), int(j)])
    return rng.choice(int(n), int(coverage * n), replace=False)
