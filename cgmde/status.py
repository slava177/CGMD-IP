"""Controller evidence vocabulary.

Exactly three logical outcomes are used everywhere a check is made:

    PASS     the stated completion set is nonempty (a checked witness, or a sound
             sufficient theorem).
    PRUNE    the stated completion set is empty (a valid contradiction, an LP
             infeasibility certificate, a valid lower bound above the cutoff).
    UNKNOWN  neither was established (feasible fractional relaxation, timeout,
             failed sufficient condition, inconclusive numerics).

Every result carries its SCOPE: the fixings, working-domain restriction and
cutoff under which it was derived. A contradiction under restricted domains
only rejects that restricted task. A contradiction under a cutoff only rejects
that cutoff task. Nothing here is ever silently promoted (UNKNOWN is never
relabelled as PRUNE. A feasibility PASS is never relabelled as a cost PASS).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

PASS = "PASS"
PRUNE = "PRUNE"
UNKNOWN = "UNKNOWN"
STATUSES = (PASS, PRUNE, UNKNOWN)


@dataclass
class Evidence:
    """Outcome of a check together with the scope in which it is valid."""

    status: str
    reason: str = ""
    # scope -------------------------------------------------------------
    cutoff: float | None = None            # tau under which the result holds (None = +inf)
    restricted_domains: bool = False       # True if working domains were narrower than the originals
    n_fixed: int = 0                       # number of fixed tokens at derivation time
    # payload -----------------------------------------------------------
    witness: np.ndarray | None = None      # full solution vector (PASS by witness)
    bound: float | None = None             # valid lower bound on the residual task, if any
    implicated: list[int] = field(default_factory=list)   # decision tokens implicated in a PRUNE
    tolerance_based: bool = True           # False only for exact (rational/integer) checks
    info: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.status not in STATUSES:
            raise ValueError(f"bad status {self.status!r}")

    @property
    def ok(self) -> bool:
        return self.status == PASS
