"""Stanford calendar and cycle aging dataset (prismatic NMC / graphite, nominal 5 Ah).

Source: M. A. Khan, C. Chu, S. Onori, Data in Brief 64 (2026) 112282, doi:10.1016/j.dib.2025.112282,
and the OSF project j2sn4 (doi:10.17605/OSF.IO/J2SN4). 24 cells were aged for 90 days at 0, 25 or 40 degC,
either in storage (80 or 100 % SoC) or in cycling (one of six charge-rate / voltage-window
combinations per temperature; 1C CC discharge); cells S2 and S18 have incomplete records and were
excluded by the authors. Reference tests at 25 degC on days 0, 10, 20, 40 and 90 (and 70 for S5-S7):
0.2C CC-CV charge, 1C CC discharge, EIS at 0/25/50/75/100 % SoC (0.1 Hz - 20 kHz).

Every aging condition is represented by a single cell, so no two cells share a future protocol;
the dataset is used only for state-level analyses at matched capacity.
"""
from __future__ import annotations

import io
import re
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from ..config import RAW_STANFORD

ARCHIVE = "j2sn4-osfstorage-archive.zip"
BASE = "NCM_Calendar_and_Cycling_Dataset"
NOMINAL_AH = 5.0

# Table 4 of the data article (transcribed from the published table image).
CONDITIONS = pd.DataFrame([
    ("S1", "calendar", "100% fixed", "4.2", None, None, 40),
    ("S3", "calendar", "100% fixed", "4.2", None, None, 0),
    ("S4", "calendar", "80% fixed", "4.1", None, None, 40),
    ("S8", "calendar", "80% fixed", "4.1", None, None, 25),
    ("S9", "calendar", "80% fixed", "4.1", None, None, 0),
    ("S6", "cycle", "0-100%", "2.5-4.2", "0.2C CC-CV", "1C CC", 25),
    ("S15", "cycle", "0-80%", "2.5-4.1", "0.2C CC-CV", "1C CC", 25),
    ("S16", "cycle", "10-90%", "3.0-4.15", "0.2C CC-CV", "1C CC", 25),
    ("S17", "cycle", "0-100%", "2.5-4.2", "1C CC", "1C CC", 25),
    ("S19", "cycle", "10-90%", "2.5-4.15", "1C CC", "1C CC", 25),
    ("S7", "cycle", "0-100%", "2.5-4.2", "0.2C CC-CV", "1C CC", 40),
    ("S20", "cycle", "10-90%", "2.5-4.1", "0.2C CC-CV", "1C CC", 40),
    ("S21", "cycle", "0-80%", "3.0-4.15", "0.2C CC-CV", "1C CC", 40),
    ("S22", "cycle", "0-100%", "2.5-4.2", "1C CC", "1C CC", 40),
    ("S23", "cycle", "0-80%", "2.5-4.1", "1C CC", "1C CC", 40),
    ("S24", "cycle", "10-90%", "3.0-4.15", "1C CC", "1C CC", 40),
    ("S5", "cycle", "0-100%", "2.5-4.2", "0.2C CC-CV", "1C CC", 0),
    ("S10", "cycle", "0-80%", "2.5-4.1", "0.2C CC-CV", "1C CC", 0),
    ("S11", "cycle", "10-90%", "3.0-4.15", "0.2C CC-CV", "1C CC", 0),
    ("S12", "cycle", "0-100%", "2.5-4.2", "1C CC", "1C CC", 0),
    ("S13", "cycle", "0-80%", "2.5-4.1", "1C CC", "1C CC", 0),
    ("S14", "cycle", "10-90%", "3.0-4.15", "1C CC", "1C CC", 0),
], columns=["cell", "ageing", "soc_range", "voltage_limits_V", "charge", "discharge", "T_degC"])
# SoC range and voltage window disagree with the pattern of the other cells for these entries.
CONDITIONS["table_inconsistency"] = CONDITIONS.cell.isin(["S19", "S20", "S21"])


def _zip(root: Path = RAW_STANFORD) -> zipfile.ZipFile:
    return zipfile.ZipFile(root / ARCHIVE)


def fcc_table(root: Path = RAW_STANFORD) -> pd.DataFrame:
    """Full charge / discharge capacities reported by the authors (long format)."""
    with _zip(root) as z:
        raw = z.read(f"{BASE}/Capacity_data/FCC by charge_discharge method.xlsx")
    out = []
    for sheet, col in (("Charging capacity", "Q_ch_reported"), ("Discharge capacity", "Q_dis_reported")):
        x = pd.read_excel(io.BytesIO(raw), sheet_name=sheet, header=None)
        hdr = x.iloc[1].tolist()
        body = x.iloc[2:].copy()
        body.columns = ["day"] + hdr[1:]
        body = body[pd.to_numeric(body["day"], errors="coerce").notna()]
        long = body.melt(id_vars="day", var_name="cell", value_name=col)
        out.append(long)
    df = out[0].merge(out[1], on=["day", "cell"], how="outer")
    df["day"] = df.day.astype(float)
    return df.dropna(subset=["Q_ch_reported", "Q_dis_reported"], how="all").reset_index(drop=True)


def capacity_curves(root: Path = RAW_STANFORD) -> pd.DataFrame:
    """Charge (0.2C CC-CV) and discharge (1C CC) voltage curves of every RPT."""
    rows = []
    with _zip(root) as z:
        names = [n for n in z.namelist() if re.search(r"Capacity_data/CDS?_t25_\d+d\.xlsx$", n)]
        for n in sorted(names):
            day = float(re.search(r"_(\d+)d\.xlsx$", n).group(1))
            special = "/CDS_" in n
            book = pd.read_excel(io.BytesIO(z.read(n)), sheet_name=None, header=None)
            for sheet, x in book.items():
                cell = sheet.split("_")[0]
                hdr_row = next(i for i in range(min(len(x), 20)) if "Cchg" in [str(v) for v in x.iloc[i].tolist()])
                cols = [str(v) for v in x.iloc[hdr_row].tolist()]
                body = x.iloc[hdr_row + 1:]
                c = {k: pd.to_numeric(body.iloc[:, cols.index(k)], errors="coerce").to_numpy() for k in ("Cchg", "Vchg0", "Cdcg", "Vdcg0")}
                rows.append(dict(cell=cell, day=day, file=n.split("/")[-1], special_file=special, **c))
    return rows


def curve_features(rec: dict) -> dict:
    Cc, Vc, Cd, Vd = (np.asarray(rec[k], float) for k in ("Cchg", "Vchg0", "Cdcg", "Vdcg0"))
    mc = np.isfinite(Cc) & np.isfinite(Vc)
    md = np.isfinite(Cd) & np.isfinite(Vd)
    out = dict(cell=rec["cell"], day=rec["day"], file=rec["file"], special_file=rec["special_file"])
    if md.sum() > 10:
        # discharge capacity axis counts the charge remaining in the cell (decreasing during discharge)
        q = Cd[md].max() - Cd[md]
        v = Vd[md]
        order = np.argsort(q, kind="mergesort")
        q, v = q[order], v[order]
        out.update(Q_dis=float(q[-1]), E_dis=float(np.trapz(v, q)), V_dis_mean=float(np.trapz(v, q) / q[-1]),
                   V_dis_start=float(v[0]), V_dis_end=float(v[-1]), n_dis=int(md.sum()))
    if mc.sum() > 10:
        out.update(Q_ch=float(np.nanmax(Cc[mc])), E_ch=float(np.trapz(Vc[mc], Cc[mc])), n_ch=int(mc.sum()))
    return out


def eis_table(root: Path = RAW_STANFORD) -> pd.DataFrame:
    """Impedance spectra measured at 25 degC (``ACR_t25`` files, csv version)."""
    rows = []
    with _zip(root) as z:
        inner = zipfile.ZipFile(io.BytesIO(z.read(f"{BASE}/EIS_data/csv/csv.zip")))
        for n in inner.namelist():
            if n.startswith("__MACOSX") or not n.endswith(".csv"):
                continue
            m = re.search(r"ACRS?_t(-?\d+)_[sS](\d+)_(\d+)d_(S\d+)", n.split("/")[-1])
            if not m:
                continue
            T, soc, day, cell = int(m.group(1)), int(m.group(2)), float(m.group(3)), m.group(4)
            df = pd.read_csv(io.BytesIO(inner.read(n)))
            df.columns = [c.strip() for c in df.columns]
            for f, re_, im in df[["Frequency", "ReZ", "ImZ"]].itertuples(index=False):
                rows.append((cell, day, T, soc, n, float(f), float(re_), float(im)))
    return pd.DataFrame(rows, columns=["cell", "day", "T_degC", "soc", "member", "f_Hz", "ReZ_mohm", "ImZ_mohm"])


def eis_features(spec: pd.DataFrame) -> dict:
    """Model-free impedance features of one spectrum (units of the source, mOhm)."""
    s = spec.sort_values("f_Hz", ascending=False)
    f, zr, zi = s.f_Hz.to_numpy(), s.ReZ_mohm.to_numpy(), s.ImZ_mohm.to_numpy()
    out = dict(R_hf=float(zr[0]), R_lf=float(zr[-1]), f_max=float(f[0]), f_min=float(f[-1]))
    # real-axis intercept: first sign change of ImZ from positive (inductive) to negative
    sign = np.sign(zi)
    idx = np.flatnonzero((sign[:-1] > 0) & (sign[1:] <= 0))
    if idx.size:
        k = idx[0]
        w = zi[k] / (zi[k] - zi[k + 1])
        out["R0"] = float(zr[k] + w * (zr[k + 1] - zr[k]))
    else:
        out["R0"] = float(zr[np.argmin(np.abs(zi))])
    out["R_span"] = out["R_lf"] - out["R0"]
    return out
