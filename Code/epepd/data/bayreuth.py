"""Bayreuth coin-cell aging dataset (Varta CP1654, NMC / graphite, nominal 120 mAh).

Source: Ramasubramanian et al., J. Energy Storage 140 (2025) 119113 and the accompanying Zenodo
record 15755725. 48 cells, 24 combinations of ambient temperature (0, 10, 25, 30, 45, 55 degC) and
C-rate (0.5, 0.75, 1, 1.5 C; 1C corresponds to 124 mA for the 124 mAh reference capacity), two cells
per condition, 70 aging cycles of 5 h (CC-CV charge to 4.2 V, 10 min rest, CC discharge to 3 V, rest
to 5 h) between a beginning-of-life check-up (M0001) and an end-of-life check-up (M0003) at 25 degC.

Check-up: CC-CV charge 0.5 C / CC-CV discharge 0.5 C to 3 V (C/50 cut-off), pseudo-OCV at 0.05 C
(charge and discharge), 10 s pulses at 1 C at 50 % SoC (charge pulses after a 3 h rest, discharge
pulses after a 110 min rest), EIS / NFRA (header metadata of the impedance files is unreliable, see
the data audit).

Files are BaSyTec exports with ``~``-prefixed headers; the column separator differs between files
(comma or whitespace) and is detected from the header line. Raw archives are read in memory.
"""
from __future__ import annotations

import io
import re
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from ..config import RAW_BAYREUTH

C_REF_AH = 0.124          # capacity used by the authors to define the C-rate
NOMINAL_AH = 0.120


def read_basytec(raw: bytes) -> tuple[pd.DataFrame, dict]:
    text = raw.decode("latin-1")
    lines = text.splitlines()
    hdr_i = next(i for i, line in enumerate(lines) if line.startswith("~Time[h]"))
    meta = {}
    for line in lines[:hdr_i]:
        m = re.match(r"~([^:]+):\s*(.*)", line)
        if m:
            meta[m.group(1).strip()] = m.group(2).strip()
    hdr = lines[hdr_i].lstrip("~")
    if "," in hdr:
        cols = hdr.split(",")
        df = pd.read_csv(io.StringIO("\n".join(lines[hdr_i + 1:])), sep=",", header=None, names=cols,
                         on_bad_lines="skip", engine="c", low_memory=False)
        meta["separator"] = "comma"
    else:
        cols = hdr.split()
        df = pd.read_csv(io.StringIO("\n".join(lines[hdr_i + 1:])), sep=r"\s+", header=None, names=cols,
                         on_bad_lines="skip", engine="python")
        meta["separator"] = "whitespace"
    num = ["Time[h]", "t-Step[h]", "Line", "U[V]", "I[A]", "Ah[Ah]", "Ah-Step", "Wh[Wh]", "Cyc-Count"]
    for c in num:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    n0 = len(df)
    df = df.dropna(subset=["Time[h]", "Line", "U[V]", "I[A]"]).reset_index(drop=True)
    meta["n_rows"] = len(df)
    meta["n_rows_unparsed"] = n0 - len(df)
    return df, meta


def segments(df: pd.DataFrame) -> pd.DataFrame:
    line = df["Line"].to_numpy()
    cmd = df["Command"].astype(str).to_numpy()
    brk = np.flatnonzero((np.diff(line) != 0) | (cmd[1:] != cmd[:-1])) + 1
    start = np.r_[0, brk]
    stop = np.r_[brk, len(df)] - 1
    t = df["Time[h]"].to_numpy()
    I = df["I[A]"].to_numpy()
    V = df["U[V]"].to_numpy()
    ah = df["Ah-Step"].to_numpy()
    wh = df["Wh[Wh]"].to_numpy()
    cs = np.r_[0.0, np.cumsum(I)]
    n = stop - start + 1
    s = pd.DataFrame(dict(seg=np.arange(len(start)), line=line[start].astype(int), cmd=cmd[start], i0=start, i1=stop,
                          n=n, t0=t[start], t1=t[stop], I_mean=(cs[stop + 1] - cs[start]) / n,
                          I_min=np.minimum.reduceat(I, start), I_max=np.maximum.reduceat(I, start),
                          V0=V[start], V1=V[stop], Ah=np.abs(ah[stop]), dWh=np.abs(wh[stop] - wh[start])))
    s["dur_h"] = s.t1 - s.t0
    return s


def _pulse(df: pd.DataFrame, seg, prev) -> dict:
    i0, i1 = int(seg.i0), int(seg.i1)
    ts = df["t-Step[h]"].to_numpy()[i0:i1 + 1] * 3600.0
    V = df["U[V]"].to_numpy()[i0:i1 + 1]
    I = df["I[A]"].to_numpy()[i0:i1 + 1]
    V_pre = float(df["U[V]"].to_numpy()[int(prev.i1)])
    Ip = float(np.median(I))
    out = dict(V_pre=V_pre, I_pulse=Ip, rest_before_h=float(prev.dur_h), t_first_s=float(ts[0]),
               duration_s=float(ts[-1]))
    for tq in (0.1, 1.0, 2.0, 5.0, 10.0):
        out[f"R_{tq:g}s"] = (V_pre - np.interp(tq, ts, V)) / -Ip if ts[0] <= tq + 0.02 and tq <= ts[-1] + 0.05 else np.nan
    return out


def _curve(df, seg, n_points=500) -> pd.DataFrame:
    i0, i1 = int(seg.i0), int(seg.i1)
    q = np.abs(df["Ah-Step"].to_numpy()[i0:i1 + 1])
    V = df["U[V]"].to_numpy()[i0:i1 + 1]
    order = np.r_[True, np.diff(q) > 0]
    q, V = q[order], V[order]
    grid = np.linspace(0, q[-1], n_points)
    return pd.DataFrame(dict(Q=grid, V=np.interp(grid, q, V)))


def extract_checkup(df: pd.DataFrame) -> tuple[dict, pd.DataFrame, pd.DataFrame]:
    s = segments(df)
    rec = {}
    dis = s[(s.cmd == "Discharge") & (np.abs(s.I_min + 0.5 * C_REF_AH) < 0.005) & (s.dur_h > 1.0) & (s.V1 < 3.02)]
    curves = []
    if len(dis):
        r = dis.iloc[-1]
        # CC part: samples at the set current; CV part: the remainder of the step at 3 V
        i0, i1 = int(r.i0), int(r.i1)
        I = df["I[A]"].to_numpy()[i0:i1 + 1]
        q = np.abs(df["Ah-Step"].to_numpy()[i0:i1 + 1])
        cc = np.abs(I - r.I_min) < 0.002
        last_cc = np.flatnonzero(cc)[-1] if cc.any() else len(I) - 1
        rec.update(Q_cccv=float(r.Ah), Q_cc=float(q[last_cc]), E_cccv=float(r.dWh), T_rel_h=float(r.t0))
        curves.append(_curve(df, r).assign(branch="cap_dis"))
    for kind, sign in (("pocv_ch", 1), ("pocv_dis", -1)):
        p = s[(np.abs(s.I_mean - sign * 0.05 * C_REF_AH) < 0.0008) & (s.dur_h > 10)]
        if len(p):
            r = p.iloc[-1]
            rec[f"Q_{kind}"] = float(r.Ah)
            rec[f"E_{kind}"] = float(r.dWh)
            curves.append(_curve(df, r).assign(branch=kind))
    pulses = []
    pl = s[(s.dur_h > 0.0025) & (s.dur_h < 0.0031) & (np.abs(s.I_mean) > 0.08)]
    for _, r in pl.iterrows():
        prev = s.iloc[int(r.seg) - 1]
        d = _pulse(df, r, prev)
        d["direction"] = "charge" if r.I_mean > 0 else "discharge"
        pulses.append(d)
    return rec, pd.DataFrame(pulses), (pd.concat(curves, ignore_index=True) if curves else pd.DataFrame())


def extract_aging(df: pd.DataFrame) -> pd.DataFrame:
    s = segments(df)
    rows = []
    t = df["Time[h]"].to_numpy()
    ts = df["t-Step[h]"].to_numpy() * 3600.0
    V = df["U[V]"].to_numpy()
    for k in range(1, len(s)):
        r = s.iloc[k]
        if r.cmd != "Discharge" or r.dur_h < 0.2 or r.V1 > 3.02:
            continue
        Iset = r.I_min
        kind = "C20" if abs(Iset) < 0.02 else "cycle"   # C/20 discharges at the first and last cycle
        prev = s.iloc[k - 1]
        i0, i1 = int(r.i0), int(r.i1)
        rec = dict(seg=int(r.seg), kind=kind, t_start_h=float(r.t0), I_set=float(Iset), Q_dis=float(r.Ah),
                   E_dis=float(r.dWh), V_mean=float(r.dWh / r.Ah) if r.Ah > 0 else np.nan,
                   dur_h=float(r.dur_h), rest_before_h=float(prev.dur_h) if prev.cmd == "Pause" else 0.0)
        if prev.cmd == "Pause":
            V_pre = V[int(prev.i1)]
            seg_t = ts[i0:i1 + 1]
            seg_V = V[i0:i1 + 1]
            for tq in (5.0, 30.0, 60.0):
                rec[f"R_{tq:g}s"] = (V_pre - np.interp(tq, seg_t, seg_V)) / -Iset if seg_t[0] <= tq else np.nan
        # charge preceding the discharge (CC-CV): find the last Charge segment before the pause
        for j in range(k - 1, max(k - 4, -1), -1):
            c = s.iloc[j]
            if c.cmd == "Charge" and c.dur_h > 0.2:
                rec.update(Q_ch=float(c.Ah), t_charge_h=float(c.dur_h))
                break
        rows.append(rec)
    out = pd.DataFrame(rows)
    if len(out):
        out["cycle"] = np.arange(1, len(out) + 1)
    return out


def inventory(root: Path = RAW_BAYREUTH) -> pd.DataFrame:
    rows = []
    for z in sorted(root.glob("F*.zip")):
        with zipfile.ZipFile(z) as zf:
            names = [n for n in zf.namelist() if not n.endswith("/")]
        rows.append(dict(cell=z.stem, zip=z.name, members=";".join(n.split("/")[-1] for n in names),
                         n_members=len(names),
                         has_bol=any(n.endswith("M0001_checkup.txt") for n in names),
                         has_aging=any(n.endswith("M0002_aging.txt") for n in names),
                         has_eol=any(n.endswith("M0003_checkup.txt") for n in names),
                         eis_files=";".join(n.split("/")[-1] for n in names if n.split("/")[-1].lower().startswith("f"))))
    return pd.DataFrame(rows)


def process_cell(cell: str, root: Path = RAW_BAYREUTH) -> dict:
    out = {"cell": cell}
    with zipfile.ZipFile(root / f"{cell}.zip") as zf:
        names = {n.split("/")[-1]: n for n in zf.namelist() if not n.endswith("/")}
        for label, fname in (("bol", "M0001_checkup.txt"), ("eol", "M0003_checkup.txt")):
            if fname in names:
                df, meta = read_basytec(zf.read(names[fname]))
                rec, pulses, curves = extract_checkup(df)
                out[f"{label}_meta"] = meta
                out[f"{label}_rec"] = rec
                out[f"{label}_pulses"] = pulses
                out[f"{label}_curves"] = curves
        if "M0002_aging.txt" in names:
            df, meta = read_basytec(zf.read(names["M0002_aging.txt"]))
            out["aging_meta"] = meta
            out["aging"] = extract_aging(df)
            m = re.search(r"_(-?\d+)\.pln", meta.get("Testplan", ""))
            out["T_plan_degC"] = float(m.group(1)) if m else np.nan
    return out
