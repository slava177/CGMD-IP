"""Wall-clock budget and component timers.

Total online cost is decomposed as
    T_online = T_init + T_model + T_prop + T_LP + T_cert + T_construct + T_MILP + T_verify.
Every component charges its own timer. The budget itself is one wall clock.
Overlapping parallel work must be reported as end-to-end wall time AND as
component resource time, never as their sum labelled latency.
"""
from __future__ import annotations

import time
from contextlib import contextmanager
from dataclasses import dataclass, field

COMPONENTS = ("init", "model", "prop", "lp", "cert", "construct", "milp", "verify", "other")


class Budget:
    """A single wall-clock budget in seconds, started at construction."""

    def __init__(self, seconds: float):
        self.limit = float(seconds)
        self.t0 = time.perf_counter()

    def spent(self) -> float:
        return time.perf_counter() - self.t0

    def left(self) -> float:
        return self.limit - self.spent()

    def ok(self, reserve: float = 0.0) -> bool:
        return self.left() > reserve


@dataclass
class Timers:
    """Accumulated seconds and call counts per component."""

    seconds: dict = field(default_factory=lambda: {k: 0.0 for k in COMPONENTS})
    calls: dict = field(default_factory=lambda: {k: 0 for k in COMPONENTS})

    @contextmanager
    def track(self, component: str):
        if component not in self.seconds:
            component = "other"
        t = time.perf_counter()
        try:
            yield
        finally:
            self.seconds[component] += time.perf_counter() - t
            self.calls[component] += 1

    def total(self) -> float:
        return float(sum(self.seconds.values()))

    def asdict(self) -> dict:
        d = {f"t_{k}": v for k, v in self.seconds.items()}
        d.update({f"n_{k}": v for k, v in self.calls.items()})
        d["t_components_total"] = self.total()
        return d


class EventLog:
    """Per-event trace: (wall time since budget start, event name, payload)."""

    def __init__(self, budget: Budget | None = None):
        self.budget = budget
        self.events: list[tuple[float, str, dict]] = []

    def log(self, name: str, **payload) -> None:
        t = self.budget.spent() if self.budget is not None else time.perf_counter()
        self.events.append((t, name, payload))
