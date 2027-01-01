"""Degradation-mode analysis by electrode balancing of pseudo-OCV curves.

Model (discharge branch, ``Q`` = charge removed from the full state):

    V(Q) = U_p(s_p0 + Q / C_p) - U_n(s_n0 + Q / C_n)

with the positive-electrode lithiation curve ``U_p(s_p)`` and the negative-electrode delithiation
curve ``U_n(s_n)`` measured on harvested half cells (see :mod:`epepd.electrochem.ocp`). The four
parameters are the electrode capacities ``C_p``, ``C_n`` (Ah, scaled to the half-cell windows) and
the electrode compositions ``s_p0``, ``s_n0`` at the start of the discharge. The cyclable lithium
inventory (lithium in both electrodes, Ah) is conserved along the curve and equals

    n_Li = C_p s_p0 + C_n (1 - s_n0).

Relative to a reference (beginning-of-life) state the degradation modes are
LAM_PE = 1 - C_p / C_p,ref,  LAM_NE = 1 - C_n / C_n,ref,  LLI = 1 - n_Li / n_Li,ref.

For the charge branch (``Q`` = charge added from the empty state) the compositions decrease:
V(Q) = U_p'(s_pe - Q / C_p) - U_n'(s_ne - Q / C_n) with the delithiation (PE) and lithiation (NE)
branches; ``s_pe`` and ``s_ne`` are the compositions at the empty state.

The fit is a bounded non-linear least-squares problem solved from several starting points. The
parameterization by the electrode compositions at both ends of the measured curve is used
internally because it is better conditioned than (C, s0).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import least_squares

S_MIN, S_MAX = -0.02, 1.02      # tolerated extrapolation of the half-cell composition range


@dataclass
class DMAResult:
    C_p: float
    C_n: float
    s_p0: float
    s_n0: float
    Q_end: float
    rmse_mV: float
    n_Li: float
    s_p1: float
    s_n1: float
    corr: np.ndarray = field(repr=False)
    cond: float = np.nan
    se_nominal: np.ndarray = field(default=None, repr=False)
    success: bool = True
    branch: str = "dis"

    def as_dict(self) -> dict:
        d = dict(C_p=self.C_p, C_n=self.C_n, s_p0=self.s_p0, s_n0=self.s_n0, s_p1=self.s_p1, s_n1=self.s_n1,
                 n_Li=self.n_Li, Q_end=self.Q_end, rmse_mV=self.rmse_mV, cond=self.cond, success=self.success,
                 branch=self.branch)
        if self.se_nominal is not None:
            for k, v in zip(("se_s_p0", "se_s_p1", "se_s_n0", "se_s_n1"), self.se_nominal):
                d[k] = float(v)
        if self.corr is not None:
            d["max_abs_corr"] = float(np.max(np.abs(self.corr - np.eye(len(self.corr)))))
        return d


class ElectrodeBalance:
    """Full-cell pseudo-OCV from two electrode composition-potential interpolants."""

    def __init__(self, U_p, U_n, branch: str = "dis"):
        self.U_p = U_p
        self.U_n = U_n
        self.branch = branch

    def compositions(self, Q, ends, Q_end):
        sp0, sp1, sn0, sn1 = ends
        f = np.asarray(Q, float) / Q_end
        return sp0 + f * (sp1 - sp0), sn0 + f * (sn1 - sn0)

    def voltage(self, Q, ends, Q_end):
        sp, sn = self.compositions(Q, ends, Q_end)
        return self.U_p(sp) - self.U_n(sn)

    @staticmethod
    def to_physical(ends, Q_end, branch="dis"):
        sp0, sp1, sn0, sn1 = ends
        if branch == "dis":
            C_p = Q_end / (sp1 - sp0)
            C_n = Q_end / (sn1 - sn0)
            n_Li = C_p * sp0 + C_n * (1.0 - sn0)
        else:  # charge: compositions decrease from the empty state
            C_p = Q_end / (sp0 - sp1)
            C_n = Q_end / (sn0 - sn1)
            # at the end of the charge (full state) PE holds C_p*s_p1, NE holds C_n*(1 - s_n1)
            n_Li = C_p * sp1 + C_n * (1.0 - sn1)
        return C_p, C_n, n_Li


def fit_pocv(Q: np.ndarray, V: np.ndarray, model: ElectrodeBalance, x0_list=None, q_window=(0.0, 1.0),
             weights=None) -> DMAResult:
    """Fit the electrode-balance model to one pseudo-OCV curve (Q in Ah from the branch start)."""
    Q = np.asarray(Q, float)
    V = np.asarray(V, float)
    Q_end = float(Q[-1])
    m = (Q >= q_window[0] * Q_end) & (Q <= q_window[1] * Q_end)
    Qf, Vf = Q[m], V[m]
    w = np.ones_like(Qf) if weights is None else np.asarray(weights, float)[m]

    def resid(x):
        return w * (model.voltage(Qf, x, Q_end) - Vf)

    if model.branch == "dis":
        lb, ub = [S_MIN, 0.3, S_MIN, 0.3], [0.7, S_MAX, 0.7, S_MAX]
        if x0_list is None:
            x0_list = [[a, b, c, d] for a in (0.05, 0.15, 0.3) for b in (0.85, 0.97) for c in (0.0, 0.05, 0.15)
                       for d in (0.8, 0.95)]
    else:
        lb, ub = [0.3, S_MIN, 0.3, S_MIN], [S_MAX, 0.7, S_MAX, 0.7]
        if x0_list is None:
            x0_list = [[b, a, d, c] for a in (0.05, 0.15, 0.3) for b in (0.85, 0.97) for c in (0.0, 0.05, 0.15)
                       for d in (0.8, 0.95)]
    best = None
    for x0 in x0_list:
        x0 = np.clip(x0, np.array(lb) + 1e-6, np.array(ub) - 1e-6)
        try:
            r = least_squares(resid, x0, bounds=(lb, ub), method="trf", x_scale="jac", ftol=1e-12, xtol=1e-12,
                              gtol=1e-12, max_nfev=2000)
        except ValueError:
            continue
        if best is None or r.cost < best.cost:
            best = r
    x = best.x
    J = best.jac
    res = best.fun / w
    dof = max(len(res) - 4, 1)
    s2 = float(np.sum(best.fun ** 2) / dof)
    try:
        JTJ = J.T @ J
        cov = np.linalg.inv(JTJ) * s2
        se = np.sqrt(np.diag(cov))
        corr = cov / np.outer(se, se)
        cond = float(np.linalg.cond(JTJ))
    except np.linalg.LinAlgError:
        se, corr, cond = np.full(4, np.nan), np.full((4, 4), np.nan), np.inf
    C_p, C_n, n_Li = ElectrodeBalance.to_physical(x, Q_end, model.branch)
    if model.branch == "dis":
        s_p0, s_n0 = x[0], x[2]
    else:
        s_p0, s_n0 = x[1], x[3]   # compositions at the full state (end of charge)
    return DMAResult(C_p=float(C_p), C_n=float(C_n), s_p0=float(s_p0), s_n0=float(s_n0), Q_end=Q_end,
                     rmse_mV=float(np.sqrt(np.mean(res ** 2)) * 1000), n_Li=float(n_Li), s_p1=float(x[1]),
                     s_n1=float(x[3]), corr=corr, cond=cond, se_nominal=se, success=bool(best.success),
                     branch=model.branch)


def degradation_modes(res_list: list[dict], ref: dict) -> list[dict]:
    """LLI, LAM_PE and LAM_NE (fractions) of every fit relative to a reference fit."""
    out = []
    for r in res_list:
        out.append(dict(r, LLI=1.0 - r["n_Li"] / ref["n_Li"], LAM_PE=1.0 - r["C_p"] / ref["C_p"],
                        LAM_NE=1.0 - r["C_n"] / ref["C_n"]))
    return out


def block_bootstrap_fit(Q, V, model: ElectrodeBalance, base: DMAResult, n_boot: int = 50, n_blocks: int = 20,
                        rng: np.random.Generator | None = None) -> np.ndarray:
    """Moving-block residual bootstrap of the fit (accounts for serially correlated residuals).

    Returns an array of shape (n_boot, 4) with (C_p, C_n, n_Li, rmse_mV).
    """
    rng = np.random.default_rng(0) if rng is None else rng
    Q = np.asarray(Q, float)
    V = np.asarray(V, float)
    ends = (base.s_p0, base.s_p1, base.s_n0, base.s_n1) if model.branch == "dis" else None
    Vhat = model.voltage(Q, ends, base.Q_end)
    e = V - Vhat
    n = len(e)
    L = max(n // n_blocks, 1)
    out = []
    for _ in range(n_boot):
        starts = rng.integers(0, n - L + 1, size=int(np.ceil(n / L)))
        eb = np.concatenate([e[s:s + L] for s in starts])[:n]
        r = fit_pocv(Q, Vhat + eb, model, x0_list=[list(ends)])
        out.append((r.C_p, r.C_n, r.n_Li, r.rmse_mV))
    return np.array(out)
