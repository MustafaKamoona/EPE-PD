"""Electrode open-circuit potentials of the Oxford NCR18650BD cells from the measured half cells.

The Oxford dataset contains slow (about C/24) galvanostatic half-cell measurements of electrode
material harvested from a pristine cell: NCA versus Li (2.49-4.29 V) and graphite versus Li
(0.04-1.50 V), each in both current directions, and the pseudo-OCV of a pristine full cell.

Conventions
-----------
``s_p``  lithiated fraction of the positive electrode, normalized by the charge passed in the
         half-cell window (0 = delithiated end at 4.29 V, 1 = lithiated end at 2.49 V);
``s_n``  delithiated fraction of the negative electrode (0 = lithiated end at 0.04-0.05 V,
         1 = delithiated end at 1.5 V).
During a full-cell discharge both ``s_p`` and ``s_n`` increase. The full-cell discharge branch is
modeled with the positive-electrode lithiation branch and the negative-electrode delithiation
branch (and vice versa for charge), so that each electrode branch carries the same current direction
as in the full cell.

The constant-voltage tails that terminate the half-cell measurements are removed before
normalization (they do not belong to the potential-composition curve), trailing padding rows (NaN)
are discarded, and a monotone (PCHIP) interpolant is built on a light running-median smoothing of
the measured curve.
"""
from __future__ import annotations

import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.interpolate import PchipInterpolator

from ..config import RAW_OXFORD
from ..data.matlab_tables import load_mat

FILES = {
    "pe_lith": "Half Cell/DHC_HC_cathode.mat",     # NCA lithiation (half-cell discharge)
    "pe_delith": "Half Cell/CH_HC_cathode.mat",    # NCA delithiation (half-cell charge)
    "ne_delith": "Half Cell/CH_HC_anode.mat",      # graphite delithiation (half-cell charge)
    "ne_lith": "Half Cell/DCH_HC_anode.mat",       # graphite lithiation (half-cell discharge)
    "fc_dis": "Half Cell/DCH_FC_POCV.mat",         # pristine full-cell pseudo-OCV, discharge
    "fc_ch": "Half Cell/CH_FC_POCV.mat",           # pristine full-cell pseudo-OCV, charge
}


def _running_median(x: np.ndarray, k: int) -> np.ndarray:
    if k <= 1:
        return x
    pad = k // 2
    xp = np.pad(x, pad, mode="edge")
    from numpy.lib.stride_tricks import sliding_window_view

    return np.median(sliding_window_view(xp, k), axis=1)


def _cc_part(I: np.ndarray, frac: float = 0.97) -> np.ndarray:
    """Mask of the constant-current part (drops the constant-voltage current taper)."""
    Iabs = np.abs(I)
    ref = np.median(Iabs[: max(10, len(Iabs) // 2)])
    m = Iabs >= frac * ref
    last = np.flatnonzero(m)[-1]
    out = np.zeros_like(m)
    out[: last + 1] = True
    return out


@dataclass
class Branch:
    name: str
    s: np.ndarray            # composition variable on [0, 1]
    U: np.ndarray            # potential (V)
    Q_total_mAh: float

    def interpolant(self):
        return PchipInterpolator(self.s, self.U, extrapolate=True)


def load_raw(root: Path = RAW_OXFORD) -> dict[str, pd.DataFrame]:
    out = {}
    with zipfile.ZipFile(root / "Half_Cell.zip") as z:
        for key, member in FILES.items():
            df = list(load_mat(z.read(member)).values())[0]
            out[key] = df
    return out


def build_branches(raw: dict[str, pd.DataFrame], n_grid: int = 2001, smooth: int = 31) -> dict[str, Branch]:
    """Composition-potential curves of the four electrode branches on a uniform grid in ``s``."""
    branches = {}
    for key in ("pe_lith", "pe_delith", "ne_delith", "ne_lith"):
        df = raw[key].dropna(subset=["Volts", "Amphr", "Amps"])
        df = df[df["Amps"].abs() > 0]
        cc = _cc_part(df["Amps"].to_numpy())
        V = df["Volts"].to_numpy()[cc]
        q = np.abs(df["Amphr"].to_numpy()[cc]) * 1000.0     # mAh
        keep = np.r_[True, np.diff(q) > 0]
        q, V = q[keep], _running_median(V[keep], smooth)
        frac = (q - q[0]) / (q[-1] - q[0])
        # express every branch in the common composition variables s_p (lithiated PE fraction)
        # and s_n (delithiated NE fraction)
        if key == "pe_lith":
            s = frac
        elif key == "pe_delith":
            s = 1.0 - frac
        elif key == "ne_delith":
            s = frac
        else:  # ne_lith
            s = 1.0 - frac
        order = np.argsort(s)
        s, V = s[order], V[order]
        grid = np.linspace(0.0, 1.0, n_grid)
        U = np.interp(grid, s, V)
        branches[key] = Branch(key, grid, U, float(q[-1] - q[0]))
    # Pseudo-equilibrium potentials: mean of the two current directions. At equal |current| the
    # symmetric part of the polarization (ohmic, charge-transfer, counter electrode) cancels; the
    # remaining difference between the branches is reported as the apparent hysteresis.
    for el in ("pe", "ne"):
        a, b = branches[f"{el}_lith"], branches[f"{el}_delith"]
        branches[f"{el}_avg"] = Branch(f"{el}_avg", a.s, 0.5 * (a.U + b.U), 0.5 * (a.Q_total_mAh + b.Q_total_mAh))
    return branches


def mean_pocv(Q_dis: np.ndarray, V_dis: np.ndarray, Q_ch: np.ndarray, V_ch: np.ndarray, n_points: int = 600):
    """Mean of the discharge and charge pseudo-OCV of a full cell on a common charge axis.

    Both branches are mapped to the state of charge defined by the charge removed from the full
    state, normalized by the capacity of the respective branch, and averaged; the result is returned
    on the discharge-capacity axis (Ah from the full state). The averaging removes the symmetric
    polarization of the low-rate measurement.
    """
    Qd, Vd = np.asarray(Q_dis, float), np.asarray(V_dis, float)
    Qc, Vc = np.asarray(Q_ch, float), np.asarray(V_ch, float)
    z_d = Qd / Qd[-1]                       # 0 = full, 1 = empty
    z_c = 1.0 - Qc / Qc[-1]                 # charge starts from the empty state
    order = np.argsort(z_c)
    z = np.linspace(0.0, 1.0, n_points)
    Vm = 0.5 * (np.interp(z, z_d, Vd) + np.interp(z, z_c[order], Vc[order]))
    return z * Qd[-1], Vm, 0.5 * (np.interp(z, z_c[order], Vc[order]) - np.interp(z, z_d, Vd))


def full_cell_curves(raw: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    """Pristine full-cell pseudo-OCV curves (Q in Ah from the start of each branch)."""
    out = {}
    for key in ("fc_dis", "fc_ch"):
        df = raw[key].dropna()
        q = np.abs(df["Capacity"].to_numpy()) / 1000.0
        V = df["Voltage"].to_numpy()
        keep = np.r_[True, np.diff(q) > 0]
        out[key] = pd.DataFrame(dict(Q=q[keep] - q[keep][0], V=V[keep]))
    return out


def branches_table(branches: dict[str, Branch]) -> pd.DataFrame:
    return pd.concat([pd.DataFrame(dict(branch=b.name, s=b.s, U=b.U)) for b in branches.values()], ignore_index=True)
