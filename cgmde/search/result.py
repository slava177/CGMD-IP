"""The result record of a solver-assisted search and the helpers that verify solver output.

Every search returns an `ArmResult`. Its ``x`` is verified on the ORIGINAL instance (`Instance.verify`),
and its ``trace`` lists (seconds since the search started, verified objective) for every incumbent
improvement.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from ..instance import Instance
from ..solver.scip import SolveResult


@dataclass
class ArmResult:
    """One search's outcome on one instance at one budget."""

    arm: str
    x: np.ndarray | None
    objective: float | None
    trace: list[tuple[float, float]] = field(default_factory=list)
    wall: float = 0.0
    status: str = "none"                      # found | none | error
    solver_seconds: float = 0.0
    dual_bound: float = -np.inf
    info: dict[str, Any] = field(default_factory=dict)

    @property
    def found(self) -> bool:
        return self.x is not None


def _verify_take(inst: Instance, res: SolveResult) -> tuple[np.ndarray | None, float | None]:
    """Accept a solver incumbent only after re-verifying it on the original instance."""
    if res.x is None:
        return None, None
    ok, info = inst.verify(res.x)
    return (res.x, float(info["objective"])) if ok else (None, None)


def _shift_trace(res: SolveResult, t0: float, inst: Instance) -> list[tuple[float, float]]:
    """SCIP's incumbent trace shifted onto the search's clock."""
    return [(float(t0 + t), float(o)) for t, o in res.trace]
