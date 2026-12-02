"""Pay every one-time library initialisation cost BEFORE any timed region starts.

Several libraries do lazy work on their first call in a process: scipy's ``linprog``
(the HiGHS backend), the first torch operation on a device (backend and CUDA context
set-up) and PySCIPOpt. If that cost lands inside a budgeted region it is charged to
whichever arm happened to run first, and only to that arm.

``cgmde.eval.run.evaluate_instance`` hoists ``root_lp`` and ``build_static`` out of
the arm loop and reports them in the separate ``t_init_shared`` column, which covers
the scipy cost for the evaluation runner. It does NOT cover the torch set-up, which
would land inside the first arm's timed region. :func:`warmup` covers both, and is
cheap enough to call unconditionally.

Usage
-----
Call once per process, before the first timed region::

    from cgmde.utils.warmup import warmup
    warmup(device=device, model=model)

It is idempotent: the second call is a no-op for anything already primed.
"""
from __future__ import annotations

import numpy as np

__all__ = ["warmup", "warmup_lp", "warmup_torch", "warmup_scip", "WARMED"]

#: Records which backends have been primed in this process.
WARMED: dict[str, bool] = {"lp": False, "torch": False, "scip": False}


def warmup_lp() -> bool:
    """Prime ``scipy.optimize.linprog``'s HiGHS backend (once per process).

    Solves a trivial two-variable LP.  Returns True if this call did the work.
    """
    if WARMED["lp"]:
        return False
    from scipy.optimize import linprog

    linprog(c=np.array([1.0, 1.0]),
            A_ub=np.array([[1.0, 1.0]]), b_ub=np.array([1.0]),
            bounds=[(0.0, 1.0), (0.0, 1.0)], method="highs")
    WARMED["lp"] = True
    return True


def warmup_torch(model=None, device: str = "cpu") -> bool:
    """Prime torch's kernels for `device`.

    A small matmul initialises the backend and, on CUDA, the context (once per process).
    The denoiser is never run here (``scripts/evaluate.py --warm-forward`` does that per
    instance). `model` is accepted for symmetry with :func:`warmup`. Never raises: a warm-up
    that fails must not fail the run, it only means the cost is paid later. Returns True if
    this call did work.
    """
    did = False
    if not WARMED["torch"]:
        try:
            import torch

            with torch.no_grad():
                a = torch.zeros((8, 8), device=device)
                (a @ a).sum().item()                      # initialises the backend / CUDA context
                if device != "cpu":
                    torch.cuda.synchronize()
        except Exception:
            return False
        WARMED["torch"] = True
        did = True
    return did


def warmup_scip() -> bool:
    """Prime PySCIPOpt (small, but free to include)."""
    if WARMED["scip"]:
        return False
    try:
        from pyscipopt import Model

        m = Model()
        m.hideOutput()
        x = m.addVar(vtype="B")
        m.setObjective(x)
        m.freeProb()
    except Exception:
        return False
    WARMED["scip"] = True
    return True


def warmup(device: str = "cpu", model=None, *, lp: bool = True, torch_: bool = True,
           scip: bool = True) -> dict[str, bool]:
    """Prime every backend that has a first-call cost. Returns what this call primed."""
    did = {}
    if lp:
        did["lp"] = warmup_lp()
    if torch_:
        did["torch"] = warmup_torch(model, device)
    if scip:
        did["scip"] = warmup_scip()
    return did
