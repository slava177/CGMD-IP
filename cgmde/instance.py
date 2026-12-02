"""Instance container, decision tokens, exact verification and serialization.

Mathematical form, minimization throughout:

    min  c^T x
    s.t. A x (<= | == | >=) b            row senses LE / EQ / GE
         lb <= x <= ub
         x_i integer for is_int[i], with an explicit finite domain when
         `domains[i]` is given (non-interval domains such as {0, 2} are allowed)

Equalities are stored directly (never split into two inequalities).

Decision TOKENS: the denoiser and the controller reason about tokens.
  * an integer variable outside any group is one token whose candidates are
    the values of its finite domain.
  * A categorical GROUP (a set of binary variables tied by sum == 1) is ONE token whose
    candidates are the group's variables. Choosing candidate a sets that variable to 1
    and the others to 0.
Continuous variables are never tokens. They are recourse and are set by an LP /
MILP backend after the integer decisions are fixed.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import scipy.sparse as sp

LE, EQ, GE = 0, 1, 2
STR_SENSE = {"<=": LE, "==": EQ, "=": EQ, ">=": GE, "L": LE, "E": EQ, "G": GE}

VAR_TOKEN, GROUP_TOKEN = 0, 1


# ---------------------------------------------------------------------------
@dataclass
class TokenSpec:
    """Ragged description of the decision tokens of one instance."""

    kind: np.ndarray            # (T,) int8: VAR_TOKEN or GROUP_TOKEN
    var: np.ndarray             # (T,) int64: variable index for VAR_TOKEN, -1 otherwise
    group: np.ndarray           # (T,) int64: group index for GROUP_TOKEN, -1 otherwise
    offsets: np.ndarray         # (T+1,) int64 into `cand_values`
    cand_values: np.ndarray     # concatenated candidates: domain VALUES (VAR) or VARIABLE INDICES (GROUP)
    var_token: np.ndarray       # (n,) int64: token owning each variable, -1 for continuous / non-decision

    @property
    def n_tokens(self) -> int:
        return int(self.kind.shape[0])

    def n_cands(self, t: int) -> int:
        return int(self.offsets[t + 1] - self.offsets[t])

    def cands(self, t: int) -> np.ndarray:
        return self.cand_values[self.offsets[t]:self.offsets[t + 1]]

    def sizes(self) -> np.ndarray:
        return np.diff(self.offsets)

    # -- encode / decode -----------------------------------------------------
    def encode(self, x: np.ndarray, atol: float = 1e-6) -> np.ndarray:
        """Full solution -> candidate index per token (raises if x is not representable)."""
        x = np.asarray(x, dtype=float)
        out = np.empty(self.n_tokens, dtype=np.int64)
        for t in range(self.n_tokens):
            cands = self.cands(t)
            if self.kind[t] == VAR_TOKEN:
                v = x[self.var[t]]
                hit = np.nonzero(np.abs(cands - v) <= atol)[0]
                if hit.size == 0:
                    raise ValueError(f"token {t}: value {v} not in domain {cands.tolist()}")
                out[t] = hit[0]
            else:
                vals = x[cands]
                ones = np.nonzero(np.abs(vals - 1.0) <= atol)[0]
                if ones.size != 1 or not np.all(np.abs(vals[np.arange(vals.size) != ones[0]]) <= atol):
                    raise ValueError(f"group token {t}: not exactly one alternative selected")
                out[t] = ones[0]
        return out

    def decode(self, tok: np.ndarray, x_base: np.ndarray) -> np.ndarray:
        """Candidate index per token (-1 = masked/unassigned, left as in x_base) -> solution vector.

        `x_base` supplies continuous values and the values of unassigned tokens.
        It is copied, never modified.
        """
        x = np.array(x_base, dtype=float, copy=True)
        for t in range(self.n_tokens):
            a = int(tok[t])
            if a < 0:
                continue
            cands = self.cands(t)
            if self.kind[t] == VAR_TOKEN:
                x[self.var[t]] = cands[a]
            else:
                x[cands] = 0.0
                x[cands[a]] = 1.0
        return x

    def apply(self, x: np.ndarray, t: int, a: int) -> None:
        """In-place assignment of candidate `a` to token `t`."""
        cands = self.cands(t)
        if self.kind[t] == VAR_TOKEN:
            x[self.var[t]] = cands[a]
        else:
            x[cands] = 0.0
            x[cands[a]] = 1.0


# ---------------------------------------------------------------------------
@dataclass
class Instance:
    name: str
    A: sp.csr_matrix
    sense: np.ndarray
    b: np.ndarray
    c: np.ndarray
    lb: np.ndarray
    ub: np.ndarray
    is_int: np.ndarray
    domains: list | None = None      # length n. np.ndarray of ints for integer vars with explicit finite domains, else None
    groups: list | None = None       # list of np.ndarray of variable indices (each a sum==1 categorical block)
    meta: dict = field(default_factory=dict)

    # -- construction / validation ----------------------------------------
    def __post_init__(self) -> None:
        self.A = sp.csr_matrix(self.A, dtype=np.float64)
        self.A.sum_duplicates()
        self.A.sort_indices()
        m, n = self.A.shape
        self.sense = np.asarray(self.sense, dtype=np.int8).reshape(m)
        self.b = np.asarray(self.b, dtype=np.float64).reshape(m)
        self.c = np.asarray(self.c, dtype=np.float64).reshape(n)
        self.lb = np.asarray(self.lb, dtype=np.float64).reshape(n)
        self.ub = np.asarray(self.ub, dtype=np.float64).reshape(n)
        self.is_int = np.asarray(self.is_int, dtype=bool).reshape(n)
        if not np.all(np.isin(self.sense, (LE, EQ, GE))):
            raise ValueError("sense must be LE/EQ/GE")
        if np.any(self.lb > self.ub):
            raise ValueError("lb > ub")
        if self.domains is not None:
            if len(self.domains) != n:
                raise ValueError("domains must have length n")
            doms = []
            for i, d in enumerate(self.domains):
                if d is None:
                    doms.append(None)
                    continue
                d = np.unique(np.asarray(d, dtype=np.int64))
                if not self.is_int[i]:
                    raise ValueError(f"domain given for continuous variable {i}")
                if d.size == 0:
                    raise ValueError(f"empty domain for variable {i}")
                if d.min() < self.lb[i] - 1e-9 or d.max() > self.ub[i] + 1e-9:
                    raise ValueError(f"domain of variable {i} exceeds its bounds")
                doms.append(d)
            self.domains = doms
        if self.groups is not None:
            seen = np.zeros(n, dtype=bool)
            gs = []
            for g in self.groups:
                g = np.asarray(g, dtype=np.int64)
                if g.size == 0:
                    raise ValueError("empty group")
                if seen[g].any():
                    raise ValueError("groups must be disjoint")
                seen[g] = True
                if not (self.is_int[g].all() and np.all(self.lb[g] >= 0) and np.all(self.ub[g] <= 1)):
                    raise ValueError("group variables must be binary")
                gs.append(g)
            self.groups = gs
        self._tokens: TokenSpec | None = None
        self._group_of: np.ndarray | None = None

    @classmethod
    def from_rows(cls, name: str, rows: list[tuple[dict, str, float]], c, lb=None, ub=None,
                  is_int=None, domains=None, groups=None, meta=None) -> "Instance":
        """Convenience constructor: rows are (coef dict {var: a}, sense str, rhs)."""
        c = np.asarray(c, dtype=float)
        n = c.size
        data, ri, ci, sense, b = [], [], [], [], []
        for r, (coef, s, rhs) in enumerate(rows):
            for j, a in coef.items():
                ri.append(r); ci.append(int(j)); data.append(float(a))
            sense.append(STR_SENSE[s]); b.append(float(rhs))
        A = sp.csr_matrix((data, (ri, ci)), shape=(len(rows), n))
        lb = np.zeros(n) if lb is None else np.asarray(lb, float)
        ub = np.ones(n) if ub is None else np.asarray(ub, float)
        is_int = np.ones(n, bool) if is_int is None else np.asarray(is_int, bool)
        return cls(name, A, np.array(sense, np.int8), np.array(b), c, lb, ub, is_int,
                   domains, groups, dict(meta or {}))

    # -- basic views --------------------------------------------------------
    @property
    def n(self) -> int:
        return int(self.A.shape[1])

    @property
    def m(self) -> int:
        return int(self.A.shape[0])

    @property
    def nnz(self) -> int:
        return int(self.A.nnz)

    @property
    def int_idx(self) -> np.ndarray:
        return np.nonzero(self.is_int)[0]

    @property
    def cont_idx(self) -> np.ndarray:
        return np.nonzero(~self.is_int)[0]

    @property
    def is_pure_ip(self) -> bool:
        return bool(self.is_int.all())

    def domain(self, i: int) -> np.ndarray:
        """Finite domain of integer variable i (explicit, or the integers in [lb, ub])."""
        if not self.is_int[i]:
            raise ValueError(f"variable {i} is continuous")
        if self.domains is not None and self.domains[i] is not None:
            return self.domains[i]
        lo, hi = self.lb[i], self.ub[i]
        if not (np.isfinite(lo) and np.isfinite(hi)):
            raise ValueError(f"integer variable {i} has an infinite bound; supply an explicit domain")
        return np.arange(int(np.ceil(lo - 1e-9)), int(np.floor(hi + 1e-9)) + 1, dtype=np.int64)

    def group_of(self) -> np.ndarray:
        """(n,) group index of each variable, -1 if none."""
        if self._group_of is None:
            g = np.full(self.n, -1, dtype=np.int64)
            for k, grp in enumerate(self.groups or []):
                g[grp] = k
            self._group_of = g
        return self._group_of

    # -- tokens --------------------------------------------------------------
    def tokens(self) -> TokenSpec:
        if self._tokens is not None:
            return self._tokens
        gof = self.group_of()
        kind, var, group, cands = [], [], [], []
        var_token = np.full(self.n, -1, dtype=np.int64)
        for k, grp in enumerate(self.groups or []):
            var_token[grp] = len(kind)
            kind.append(GROUP_TOKEN); var.append(-1); group.append(k); cands.append(grp.astype(np.int64))
        for i in range(self.n):
            if self.is_int[i] and gof[i] < 0:
                var_token[i] = len(kind)
                kind.append(VAR_TOKEN); var.append(i); group.append(-1); cands.append(self.domain(i))
        offsets = np.zeros(len(kind) + 1, dtype=np.int64)
        if kind:
            offsets[1:] = np.cumsum([c_.size for c_ in cands])
        self._tokens = TokenSpec(np.asarray(kind, np.int8), np.asarray(var, np.int64),
                                 np.asarray(group, np.int64), offsets,
                                 np.concatenate(cands) if cands else np.zeros(0, np.int64), var_token)
        return self._tokens

    # -- objective / rows ------------------------------------------------------
    def objective(self, x: np.ndarray) -> float:
        return float(self.c @ np.asarray(x, dtype=float))

    def activity(self, x: np.ndarray) -> np.ndarray:
        return np.asarray(self.A @ np.asarray(x, dtype=float)).ravel()

    def violation(self, x: np.ndarray) -> np.ndarray:
        """Per-row constraint violation (>0 means violated), in absolute units."""
        r = self.activity(x)
        v = np.zeros(self.m)
        le, ge, eq = self.sense == LE, self.sense == GE, self.sense == EQ
        v[le] = np.maximum(0.0, r[le] - self.b[le])
        v[ge] = np.maximum(0.0, self.b[ge] - r[ge])
        v[eq] = np.abs(r[eq] - self.b[eq])
        return v

    # -- exact-as-possible verification -------
    def verify(self, x: np.ndarray, tau: float | None = None, atol: float = 1e-6,
               rtol: float = 1e-9) -> tuple[bool, dict[str, Any]]:
        """Independent check of a full solution against the ORIGINAL instance.

        Integer variables must be within `atol` of an integer AND that integer must
        belong to the exact domain (bounds or explicit finite domain, checked
        exactly after rounding). Continuous variables must respect their bounds
        within `atol`. Rows are checked with tolerance atol + rtol * max(|b|, |activity|).
        The cutoff, if given, is checked as objective <= tau + atol * max(1, |tau|).
        The tolerances used are recorded in the returned info.
        """
        info: dict[str, Any] = {"atol": atol, "rtol": rtol}
        x = np.asarray(x, dtype=float)
        if x.shape != (self.n,):
            return False, {**info, "reason": "shape", "got": tuple(x.shape)}
        if not np.all(np.isfinite(x)):
            return False, {**info, "reason": "non_finite"}
        xr = x.copy()
        ii = self.int_idx
        integral = bool(np.all(np.abs(x[ii] - np.round(x[ii])) <= atol)) if ii.size else True
        info["integral"] = integral
        xr[ii] = np.round(x[ii])
        # exact domain membership after rounding
        in_domain = True
        if ii.size:
            in_domain = bool(np.all(xr[ii] >= self.lb[ii] - 1e-9) and np.all(xr[ii] <= self.ub[ii] + 1e-9))
            if in_domain and self.domains is not None:
                for i in ii:
                    d = self.domains[i]
                    if d is not None and not np.any(d == int(xr[i])):
                        in_domain = False
                        break
        info["in_domain"] = in_domain
        cc = self.cont_idx
        bound_viol = 0.0
        if cc.size:
            bound_viol = float(np.max(np.maximum(self.lb[cc] - xr[cc], xr[cc] - self.ub[cc])))
        info["bound_violation"] = bound_viol
        in_bounds = bound_viol <= atol
        r = self.activity(xr)
        viol = self.violation(xr)
        tol_row = atol + rtol * np.maximum(np.abs(self.b), np.abs(r))
        info["max_violation"] = float(viol.max()) if self.m else 0.0
        info["n_violated"] = int(np.sum(viol > tol_row))
        rows_ok = info["n_violated"] == 0
        obj = self.objective(xr)
        info["objective"] = obj
        feasible = integral and in_domain and in_bounds and rows_ok
        info["feasible"] = feasible
        ok = feasible
        if tau is not None:
            info["cutoff"] = tau
            meets = obj <= tau + atol * max(1.0, abs(tau))
            info["meets_cutoff"] = bool(meets)
            ok = ok and bool(meets)
        if not ok:
            info["reason"] = ("not_integral" if not integral else "out_of_domain" if not in_domain
                              else "continuous_out_of_bounds" if not in_bounds
                              else "rows_violated" if not rows_ok else "above_cutoff")
        return bool(ok), info

    # -- serialization -----------------------------------------------------------
    def save_npz(self, path: str) -> None:
        dom_flag = np.zeros(self.n, dtype=np.int8)
        dom_off = np.zeros(self.n + 1, dtype=np.int64)
        dom_vals = []
        if self.domains is not None:
            for i, d in enumerate(self.domains):
                if d is not None:
                    dom_flag[i] = 1
                    dom_vals.append(d)
                dom_off[i + 1] = dom_off[i] + (0 if d is None else d.size)
        grp_off = np.zeros(len(self.groups or []) + 1, dtype=np.int64)
        grp_vals = []
        for k, g in enumerate(self.groups or []):
            grp_vals.append(g)
            grp_off[k + 1] = grp_off[k] + g.size
        np.savez_compressed(
            path, name=np.array(self.name), A_data=self.A.data, A_indices=self.A.indices,
            A_indptr=self.A.indptr, shape=np.array(self.A.shape), sense=self.sense, b=self.b,
            c=self.c, lb=self.lb, ub=self.ub, is_int=self.is_int, dom_flag=dom_flag,
            dom_off=dom_off, dom_vals=np.concatenate(dom_vals) if dom_vals else np.zeros(0, np.int64),
            grp_off=grp_off, grp_vals=np.concatenate(grp_vals) if grp_vals else np.zeros(0, np.int64),
            meta=np.array(json.dumps(self.meta, default=_json_default)))

    @classmethod
    def load_npz(cls, path: str) -> "Instance":
        z = np.load(path, allow_pickle=False)
        shape = tuple(int(s) for s in z["shape"])
        A = sp.csr_matrix((z["A_data"], z["A_indices"], z["A_indptr"]), shape=shape)
        n = shape[1]
        domains = None
        if z["dom_flag"].any():
            off, vals = z["dom_off"], z["dom_vals"]
            domains = [vals[off[i]:off[i + 1]] if z["dom_flag"][i] else None for i in range(n)]
        groups = None
        if z["grp_off"].size > 1:
            off, vals = z["grp_off"], z["grp_vals"]
            groups = [vals[off[k]:off[k + 1]] for k in range(off.size - 1)]
        return cls(str(z["name"]), A, z["sense"], z["b"], z["c"], z["lb"], z["ub"], z["is_int"],
                   domains, groups, json.loads(str(z["meta"])))


def _json_default(o):
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    return str(o)
