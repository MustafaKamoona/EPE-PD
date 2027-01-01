"""Quasi-static observation model: electrochemical state -> measured performance.

The C/2 reference discharge of the Oxford RPT (1.5 A from a CC-CV full charge to 2.5 V, about
2 h) is described by a single-particle model with the quasi-steady (polynomial) approximation of
solid diffusion and an effective resistance:

    V(Q) = U_p(s_p0 + Q / C_p + d_p) - U_n(s_n0 + Q / C_n + d_n) - I R_eff(Q),         (1)
    d_x  = tau_x I / (15 * 3600 * C_x),   x = p, n,                                        (2)

with the half-cell potential curves of :mod:`epepd.electrochem.ocp` (discharge-direction branches,
i.e. NCA lithiation and graphite delithiation), the electrode capacities ``C_p``, ``C_n`` (Ah) and
the compositions ``s_p0``, ``s_n0`` at the full state. ``d_x`` is the difference between the
particle-surface and particle-average composition of a spherical particle with a parabolic
concentration profile (c_surf - c_avg = R^2 / (15 D) dc_avg/dt; tau_x = R_x^2 / D_x in seconds):
the electrode potential is set by the surface composition. Because d_x scales with 1 / C_x, loss
of active material increases the diffusion polarization at the same current. The full state is
fixed by the end of the CC-CV charge (charge-direction branches at the end-of-charge voltage) and by
lithium conservation:

    U_p,ch(s_p0) - U_n,ch(s_n0) = V_max,   n_Li = C_p s_p0 + C_n (1 - s_n0).              (3)

Configuration used in the study: the pipeline (stage s08 and the model stages that reuse it, see
:func:`epepd.electrochem.rom_validation.avg_potentials`) fills every branch slot of
:class:`Potentials` with the branch-averaged half-cell potentials, the pseudo-equilibrium description
of the degradation-mode analysis, and fixes the full state at the effective voltage V_full,eff (the
median branch-averaged open-circuit voltage of the DMA full states) instead of the charge branches.

The effective resistance is the measured 10-s pulse resistance profile scaled by ``k_R``.
Parameters of the observation model: ``k_R``, ``tau_p``, ``tau_n``; they are estimated on
calibration groups and evaluated on held-out groups (stage s08). With ``tau_p = tau_n = 0`` the
model reduces to the open-circuit-potential-plus-resistance description.

The measured half-cell curves cover the composition window [0, 1]; outside it the potentials are
extended linearly with the end slopes (a polynomial extrapolation of the interpolant would be
unbounded), and the full state is searched only on the composition range admitted by lithium
conservation, on which eq. (3) is monotone and has a unique root.

Outputs: discharge capacity Q (Ah) and energy E (Wh) to the cut-off voltage V_min.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import brentq

from . import ocp

V_MAX, V_MIN = 4.2, 2.5
SOC_PULSES = np.array([0.2, 0.5, 0.8])          # nominal SoC of the pulse blocks (C/2-capacity based)
S_MARGIN = 0.05                                  # composition margin beyond the measured window


class SafePotential:
    """Electrode potential U(s): the monotone interpolant inside [0, 1], linear extension with the
    end slopes outside (bounded growth, monotonicity preserved)."""

    def __init__(self, f):
        self.f = f
        d = f.derivative()
        self.u0, self.g0 = float(f(0.0)), float(d(0.0))
        self.u1, self.g1 = float(f(1.0)), float(d(1.0))

    def __call__(self, s):
        s = np.asarray(s, float)
        out = self.f(np.clip(s, 0.0, 1.0))
        out = np.where(s < 0.0, self.u0 + self.g0 * s, out)
        out = np.where(s > 1.0, self.u1 + self.g1 * (s - 1.0), out)
        return out if out.ndim else float(out)


@dataclass
class Potentials:
    U_p_dis: object
    U_n_dis: object
    U_p_ch: object
    U_n_ch: object
    U_p_avg: object
    U_n_avg: object

    @classmethod
    def from_half_cells(cls) -> "Potentials":
        br = ocp.build_branches(ocp.load_raw())
        w = lambda k: SafePotential(br[k].interpolant())
        return cls(w("pe_lith"), w("ne_delith"), w("pe_delith"), w("ne_lith"), w("pe_avg"), w("ne_avg"))


def full_state(P: Potentials, C_p: float, C_n: float, n_Li: float, V_full: float = V_MAX,
               branch: str = "ch") -> tuple[float, float]:
    """Electrode compositions (s_p0, s_n0) at the end of the CC-CV charge, eq. (3).

    f(s_p) = U_p(s_p) - U_n(s_n(s_p)) - V_full decreases monotonically in s_p (U_p decreases with
    lithiation, s_n increases with s_p and U_n increases with delithiation), so the root is unique on
    the range where both compositions lie within the window extended by ``S_MARGIN``."""
    Up, Un = (P.U_p_ch, P.U_n_ch) if branch == "ch" else (P.U_p_avg, P.U_n_avg)

    def sn_of(sp):
        return 1.0 - (n_Li - C_p * sp) / C_n

    def f(sp):
        return float(Up(sp) - Un(sn_of(sp)) - V_full)

    lo = max(-S_MARGIN, (n_Li - (1.0 + S_MARGIN) * C_n) / C_p)
    hi = min(1.0 + S_MARGIN, (n_Li + S_MARGIN * C_n) / C_p)
    if hi <= lo:
        raise ValueError("no composition satisfies lithium conservation within the electrode windows")
    flo, fhi = f(lo), f(hi)
    if np.sign(flo) == np.sign(fhi):
        # the voltage cannot reach V_full inside the admissible range: take the closest end
        sp = lo if abs(flo) < abs(fhi) else hi
    else:
        sp = brentq(f, lo, hi, xtol=1e-12)
    return float(sp), float(sn_of(sp))


def resistance_profile(R_pulses: np.ndarray, soc_points=None):
    """Linear interpolation of the 10-s pulse resistances at the pulse SoCs (default 0.2/0.5/0.8;
    the measured SoCs of the pulses can be given), constant outside the measured range."""
    R = np.asarray(R_pulses, float)
    S = SOC_PULSES if soc_points is None else np.asarray(soc_points, float)
    ok = np.isfinite(R) & np.isfinite(S)
    if ok.sum() == 0:
        raise ValueError("no pulse resistance")
    order = np.argsort(S[ok])
    soc, Rv = S[ok][order], R[ok][order]
    return lambda s: np.interp(s, soc, Rv, left=Rv[0], right=Rv[-1])


LAMBDA1_SQ = 4.493409457909064 ** 2      # slowest diffusion mode of a sphere (tan x = x)


def diffusion_offset(Q, I: float, C: float, tau: float):
    """Surface-minus-average composition of a spherical particle, eq. (2), with the one-mode
    build-up after the current step: d(t) = d_ss (1 - exp(-lambda_1^2 t / tau)), t = 3600 Q / I."""
    if tau <= 0 or I <= 0:
        return np.zeros_like(np.asarray(Q, float))
    d_ss = tau * I / (15.0 * 3600.0 * C)
    t = 3600.0 * np.asarray(Q, float) / I
    return d_ss * (1.0 - np.exp(-LAMBDA1_SQ * t / tau))


def discharge(P: Potentials, C_p: float, C_n: float, n_Li: float, R_pulses, I: float = 1.5, k_R: float = 1.0,
              tau_p: float = 0.0, tau_n: float = 0.0, V_full: float = V_MAX, V_cut: float = V_MIN, n: int = 1500,
              s_start=None, soc_points=None) -> dict:
    """Constant-current discharge from the full state, eqs. (1)-(2). Returns capacity, energy and curve.

    The resistance profile is defined on the SoC relative to the C/2 capacity (as in the RPT);
    the capacity is therefore found by a short fixed-point iteration."""
    sp0, sn0 = full_state(P, C_p, C_n, n_Li, V_full) if s_start is None else s_start
    Rf = resistance_profile(R_pulses, soc_points)
    # largest charge before either electrode surface leaves the extended composition range
    dp_ss = tau_p * I / (15.0 * 3600.0 * C_p) if tau_p > 0 else 0.0
    dn_ss = tau_n * I / (15.0 * 3600.0 * C_n) if tau_n > 0 else 0.0
    Q_max = min((1.0 + S_MARGIN - sp0 - dp_ss) * C_p, (1.0 + S_MARGIN - sn0 - dn_ss) * C_n)
    Q = np.linspace(0.0, max(Q_max, 1e-3), n)
    U = (P.U_p_dis(sp0 + Q / C_p + diffusion_offset(Q, I, C_p, tau_p))
         - P.U_n_dis(sn0 + Q / C_n + diffusion_offset(Q, I, C_n, tau_n)))
    Qc = Q_max
    for _ in range(4):
        soc = 1.0 - Q / max(Qc, 1e-6)
        V = U - I * k_R * Rf(np.clip(soc, 0.0, 1.0))
        below = np.flatnonzero(V <= V_cut)
        if len(below) == 0:
            Q_new = Q[-1]
        elif below[0] == 0:
            Q_new = 0.0
        else:
            j = below[0]
            Q_new = Q[j - 1] + (V[j - 1] - V_cut) / (V[j - 1] - V[j]) * (Q[j] - Q[j - 1])
        if abs(Q_new - Qc) < 1e-6:
            Qc = Q_new
            break
        Qc = Q_new
    m = Q <= Qc
    Qm, Vm = np.r_[Q[m], Qc], np.r_[V[m], np.interp(Qc, Q, V)]
    E = float(np.trapezoid(Vm, Qm)) if len(Qm) > 1 else 0.0
    return dict(Q=float(Qc), E=float(E), V_mean=float(E / Qc) if Qc > 0 else np.nan, s_p0=sp0, s_n0=sn0,
                curve_Q=Qm, curve_V=Vm)


def predict_from_measured_ocv(Q24: np.ndarray, V24: np.ndarray, R_pulses, I: float = 1.5, I24: float = 0.125,
                              k_R: float = 1.0, V_cut: float = V_MIN, soc_points=None) -> dict:
    """Variant of eq. (1) with the measured C/24 discharge curve as open-circuit reference:
    V(Q) = V_24(Q) - (I - I24) R_eff(Q). Used to validate the resistance correction separately
    from the electrode-balance description of the OCV."""
    Q24, V24 = np.asarray(Q24, float), np.asarray(V24, float)
    Rf = resistance_profile(R_pulses, soc_points)
    Qc = Q24[-1]
    for _ in range(4):
        soc = 1.0 - Q24 / max(Qc, 1e-6)
        V = V24 - (I - I24) * k_R * Rf(np.clip(soc, 0.0, 1.0))
        below = np.flatnonzero(V <= V_cut)
        if len(below) == 0:
            Q_new = Q24[-1]
        elif below[0] == 0:
            Q_new = 0.0
        else:
            j = below[0]
            Q_new = Q24[j - 1] + (V[j - 1] - V_cut) / (V[j - 1] - V[j]) * (Q24[j] - Q24[j - 1])
        if abs(Q_new - Qc) < 1e-6:
            Qc = Q_new
            break
        Qc = Q_new
    m = Q24 <= Qc
    Qm, Vm = np.r_[Q24[m], Qc], np.r_[V[m], np.interp(Qc, Q24, V)]
    E = float(np.trapezoid(Vm, Qm)) if len(Qm) > 1 else 0.0
    return dict(Q=float(Qc), E=E, curve_Q=Qm, curve_V=Vm)
