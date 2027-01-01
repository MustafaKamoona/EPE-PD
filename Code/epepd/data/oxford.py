"""Oxford path-dependent degradation datasets (Parts 1-3): inventory, cleaning and feature extraction.

Source: Raj, Wang, Monroe and Howey (University of Oxford), "Path Dependent Battery Degradation
Dataset" Parts 1-3 (Oxford Research Archive). Panasonic NCR18650BD cells (NCA / graphite, nominal
3 Ah) in ten groups, tested at 24 degC on a Maccor 4200. Every record is a MATLAB table with the
columns Cyc, Step, TestTime [min], StepTime [min], Amphr [Ah], Watthr [Wh], Amps [A] (positive =
charge), Volts [V], a temperature column (``Temp1`` in Part 1, ``Temp`` in Parts 2-3, absent in
some Part 3 files) and unused VARx columns.

Reference performance test (RPT), identical in all parts except that Parts 1-2 add a 10 A pulse:
    rest 3 h -> CC-CV charge C/2 to 4.2 V (C/60 cut-off) -> rest 1 h -> CC discharge C/2 to 2.5 V
    -> rest 1 h -> CC-CV charge -> rest 2 h -> C/24 discharge to 2.5 V -> rest 30 min
    -> C/24 charge to 4.2 V -> rest 1 h -> pulse blocks at 80, 50 and 20 % SoC (SoC set by C/2
    discharges relative to the C/2 capacity of the same RPT), each block consisting of 36 s pulses
    at -1.5 A and +1.5 A separated by 30 min rests (Parts 1-2: followed by a 36 s, -10 A pulse).
The second beginning-of-life record of Groups 1-4 (``TPGx.2``) contains the C/2 capacity test and
the pulse blocks without the C/24 test ("pulse-only RPT").

RPTs are identified from the electrical signature of the test (current levels, durations and
voltage limits) rather than from step numbers, because step numbering differs between the parts and
some files contain several RPTs or RPTs embedded in an aging profile. The detections are checked
against the authors' guides to the data files in the data audit.

Record cleaning (in memory; the raw archives are never modified). Some exports contain rows that
cannot be placed on the time axis of the record; they are removed and counted:
  * sentinel rows: ``Cyc == 393487`` together with ``TestTime = 1.3258e15`` and a stuck current of
    +-0.546883 A (records of G1 cell 9 and G4 cell 19); these rows are fragments written out of
    order (partly duplicating valid rows) whose current is invalid;
  * rows with non-finite or physically impossible values (|I| > 12 A, V outside 1-4.6 V, times
    outside 0-2e5 min);
  * isolated values corrupted at bit level (e.g. TestTime = 5e-308): within a step the offset
    TestTime - StepTime is exactly constant in clean records, so rows deviating by > 3 s from both
    neighbors, which agree with each other, are removed; isolated current/voltage spikes inside a
    step are removed in the same way;
  * rows out of chronological order after the steps above.
"""
from __future__ import annotations

import json
import re
import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from ..config import DATA_CACHE, RAW_OXFORD
from .matlab_tables import load_table

EXTRACTION_VERSION = "v3"
NOMINAL_CAPACITY_AH = 3.0
I_C2, I_C4, I_C24 = 1.5, 0.75, 0.125
KEEP_COLUMNS = ["Step", "TestTime", "StepTime", "Amphr", "Watthr", "Amps", "Volts", "Temp1"]
SENTINEL_CYC = 393487.0
MAX_TIME_MIN = 2.0e5

# Group metadata from the dataset read-me files and guides (Parts 1-3).
GROUPS = {
    1: dict(part="1-2", cells=[9, 15, 20], cycling_rate="C/2", charge="CC", cycling_days=1,
            calendar_days=5, calendar_condition="90% SoC",
            protocol="1 d CC cycling at C/2 + 5 d rest at 90% SoC"),
    2: dict(part="1-2", cells=[3, 4, 8], cycling_rate="C/4", charge="CC", cycling_days=1,
            calendar_days=5, calendar_condition="90% SoC",
            protocol="1 d CC cycling at C/4 + 5 d rest at 90% SoC"),
    3: dict(part="1-2", cells=[10, 11, 14], cycling_rate="C/2", charge="CC", cycling_days=2,
            calendar_days=10, calendar_condition="90% SoC",
            protocol="2 d CC cycling at C/2 + 10 d rest at 90% SoC"),
    4: dict(part="1-2", cells=[12, 18, 19], cycling_rate="C/4", charge="CC", cycling_days=2,
            calendar_days=10, calendar_condition="90% SoC",
            protocol="2 d CC cycling at C/4 + 10 d rest at 90% SoC"),
    5: dict(part="2", cells=[5, 6, 16], cycling_rate="C/2", charge="CC", cycling_days=None,
            calendar_days=0, calendar_condition="none", protocol="continuous CC cycling at C/2"),
    6: dict(part="2", cells=[1], cycling_rate="none", charge="none", cycling_days=0,
            calendar_days=None, calendar_condition="90% SoC", protocol="calendar ageing at 90% SoC"),
    7: dict(part="3", cells=[4, 19, 27], cycling_rate="C/2", charge="CC-CV", cycling_days=1,
            calendar_days=5, calendar_condition="90% SoC",
            protocol="1 d CC-CV cycling at C/2 + 5 d rest at 90% SoC"),
    8: dict(part="3", cells=[5, 18, 20], cycling_rate="C/2", charge="CC-CV", cycling_days=2,
            calendar_days=10, calendar_condition="90% SoC",
            protocol="2 d CC-CV cycling at C/2 + 10 d rest at 90% SoC"),
    9: dict(part="3", cells=[1, 8, 9], cycling_rate="C/2", charge="CC-CV", cycling_days=1,
            calendar_days=5, calendar_condition="4.2 V (float)",
            protocol="1 d CC-CV cycling at C/2 + 5 d float at 4.2 V"),
    10: dict(part="3", cells=[2, 22, 25], cycling_rate="C/2", charge="CC-CV", cycling_days=2,
             calendar_days=10, calendar_condition="4.2 V (float)",
             protocol="2 d CC-CV cycling at C/2 + 10 d float at 4.2 V"),
}

# Member-name corrections. The Part 1 archive of Group 3 contains "TPG3.17-Cell15.mat" and
# "TPG3.18-Cell15.mat", but cell 15 belongs to Group 1 (which has its own TPG1.17/TPG1.18 files)
# and the authors' guide to the Part 1 data files lists TPG3.17 (RPT11) and TPG3.18 (RPT12) for
# Group 3 cell 14, which otherwise has no files 17 and 18. The capacities, energies and
# resistances of the two files continue the trajectory of cell 14 (data audit). They are therefore
# assigned to cell 14; analyses are repeated without them as a sensitivity check.
MEMBER_CELL_CORRECTIONS = {
    ("Group_3.zip", "Group 3/TPG3.17-Cell15.mat"): 14,
    ("Group_3.zip", "Group 3/TPG3.18-Cell15.mat"): 14,
}

_MEMBER_RE = re.compile(
    r"TPG(?P<group>\d+)(?:\.(?P<idx>\d+))?(?:\.?(?P<eol>EoL))?\s*-\s*Cell\s*(?P<cell>\d+)\.mat$",
    re.IGNORECASE)


def cell_id(group: int, cell: int) -> str:
    return f"OX-G{group:02d}-C{cell:02d}"


def parse_member(name: str) -> dict | None:
    """Parse ``Group 1/TPG1.4 - Cell 15.mat`` style member names."""
    base = name.split("/")[-1]
    m = _MEMBER_RE.search(base)
    if not m:
        return None
    idx = m.group("idx")
    eol = m.group("eol") is not None
    file_index = int(idx) if idx is not None else (10_000 if eol else 1)
    # "TPG5.13EoL" keeps its number; "TPG7.EoL" is the final file of the cell.
    order = file_index + (0.5 if (eol and idx is not None) else 0.0)
    return dict(group=int(m.group("group")), cell=int(m.group("cell")), file_index=file_index,
                eol=eol, order=order, file_label=base[:-4])


def inventory(root: Path = RAW_OXFORD) -> pd.DataFrame:
    """List every cell-test record of the three parts (one row per zip member)."""
    rows = []
    for zpath in sorted(root.rglob("Group_*.zip")):
        part = 3 if "Part_3" in zpath.parts else (2 if "Part_2" in zpath.parts else 1)
        rel = str(zpath.relative_to(root))
        with zipfile.ZipFile(zpath) as z:
            for info in z.infolist():
                if info.is_dir() or not info.filename.lower().endswith(".mat"):
                    continue
                meta = parse_member(info.filename)
                if meta is None:
                    rows.append(dict(zip=rel, member=info.filename, part=part, parse_error=True))
                    continue
                meta["cell_in_name"] = meta["cell"]
                corr = MEMBER_CELL_CORRECTIONS.get((rel.replace("\\", "/"), info.filename)) if part == 1 else None
                meta["name_corrected"] = corr is not None
                if corr is not None:
                    meta["cell"] = corr
                rows.append(dict(zip=rel, member=info.filename, part=part, crc32=f"{info.CRC:08x}",
                                 size=info.file_size, parse_error=False, **meta))
    inv = pd.DataFrame(rows)
    inv["cell_id"] = [cell_id(g, c) for g, c in zip(inv.group, inv.cell)]
    inv = inv.sort_values(["group", "cell", "order"]).reset_index(drop=True)
    # Duplicate members (same cell and file index) indicate overlapping exports. The only case,
    # Group 2/TPG2.21-Cell8.mat (Parts 1 and 2), contains identical electrical data in both
    # archives (verified row by row in the data audit); the copy of the earliest part is used.
    inv["duplicate"] = inv.duplicated(["cell_id", "order"], keep=False)
    inv = inv.sort_values(["cell_id", "order", "part"]).reset_index(drop=True)
    inv["use"] = ~inv.duplicated(["cell_id", "order"], keep="first") & ~inv.parse_error
    inv = inv.sort_values(["group", "cell", "order", "part"]).reset_index(drop=True)
    return inv


# --------------------------------------------------------------------------------------------
# Reading and cleaning
# --------------------------------------------------------------------------------------------

def _isolated_deviation(x: np.ndarray, same_step: np.ndarray, tol: float, max_len: int = 3) -> np.ndarray:
    """Rows forming a block of <= ``max_len`` values that deviate by more than ``tol`` from the
    rows on both sides of the block, which agree with each other within ``tol`` (same step)."""
    n = len(x)
    flag = np.zeros(n, dtype=bool)
    if n < 3:
        return flag
    for k in range(1, max_len + 1):
        if n < k + 2:
            break
        left = x[:n - k - 1]               # row i-1
        right = x[k + 1:]                  # row i+k
        ok_ends = np.abs(left - right) <= tol
        dev = np.ones(n - k - 1, dtype=bool)
        for j in range(k):
            mid = x[1 + j:n - k + j]       # row i+j
            dev &= (np.abs(mid - left) > tol) & (np.abs(mid - right) > tol)
        # the whole window i-1 .. i+k must lie within one step
        st = np.ones(n - k - 1, dtype=bool)
        for j in range(k + 1):
            st &= same_step[j:n - k - 1 + j]
        cand = np.flatnonzero(ok_ends & dev & st) + 1
        for j in range(k):
            flag[cand + j] = True
    return flag


def clean_record(raw: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Remove rows that cannot be placed on the time axis; return the cleaned table and counts."""
    if "Temp1" not in raw.columns and "Temp" in raw.columns:
        raw = raw.rename(columns={"Temp": "Temp1"})
    temp_col = "Temp1" if "Temp1" in raw.columns else ""
    cols = [c for c in ["Cyc"] + KEEP_COLUMNS if c in raw.columns]
    df = raw[cols].copy()
    diag = dict(n_rows_raw=int(len(df)), temperature_column=temp_col,
                missing_columns=";".join(c for c in KEEP_COLUMNS if c not in df.columns))
    # 1) sentinel rows (out-of-order fragments with invalid current): their Amphr increments are
    #    kept as an estimate of the charge throughput they represent
    if "Cyc" in df.columns:
        cyc = df["Cyc"]
        if cyc.dtype == object:
            # some exports store the cycle counter as a MATLAB cell array with empty entries
            cyc = pd.to_numeric(cyc.map(lambda v: v if np.isscalar(v) else (v.item() if np.size(v) == 1 else np.nan)),
                                errors="coerce")
        sent = (cyc.to_numpy(dtype=float) == SENTINEL_CYC)
    else:
        sent = np.zeros(len(df), dtype=bool)
    ah_dis_s = ah_ch_s = 0.0
    if sent.any() and "Amphr" in df.columns and "StepTime" in df.columns:
        S = df.loc[sent, ["Step", "StepTime", "Amphr", "Amps"]].reset_index(drop=True)
        brk = np.r_[True, (np.diff(S.Step.to_numpy()) != 0) | (np.diff(S.StepTime.to_numpy()) < 0)]
        rid = np.cumsum(brk)
        g = S.groupby(rid)
        inc = (g.Amphr.last() - g.Amphr.first()).clip(lower=0)
        sign = np.sign(g.Amps.median())
        ah_dis_s = float(inc[sign < 0].sum())
        ah_ch_s = float(inc[sign > 0].sum())
    diag.update(n_rows_sentinel=int(sent.sum()), Ah_dis_sentinel=ah_dis_s, Ah_ch_sentinel=ah_ch_s)
    df = df.loc[~sent]
    # 2) non-finite and 3) physically impossible values
    core = [c for c in ["Step", "TestTime", "StepTime", "Amps", "Volts"] if c in df.columns]
    fin = np.isfinite(df[core].to_numpy()).all(axis=1)
    diag["n_rows_nonfinite"] = int((~fin).sum())
    df = df.loc[fin]
    t = df["TestTime"].to_numpy()
    ok = (t >= 0) & (t <= MAX_TIME_MIN) & (np.abs(df["Amps"].to_numpy()) <= 12.0) \
        & (df["Volts"].to_numpy() >= 1.0) & (df["Volts"].to_numpy() <= 4.6)
    if "StepTime" in df.columns:
        stt = df["StepTime"].to_numpy()
        ok &= (stt >= 0) & (stt <= MAX_TIME_MIN)
    diag["n_rows_implausible"] = int((~ok).sum())
    df = df.loc[ok].reset_index(drop=True)
    # 4) isolated corrupted values inside a step
    step = df["Step"].to_numpy()
    same = np.r_[step[1:] == step[:-1], False]          # row i and i+1 in the same step
    bad = np.zeros(len(df), dtype=bool)
    if "StepTime" in df.columns:
        off = df["TestTime"].to_numpy() - df["StepTime"].to_numpy()
        bad |= _isolated_deviation(off, same, tol=0.05)
    bad |= _isolated_deviation(df["Amps"].to_numpy(), same, tol=0.3)
    bad |= _isolated_deviation(df["Volts"].to_numpy(), same, tol=0.15)
    diag["n_rows_isolated_corrupt"] = int(bad.sum())
    df = df.loc[~bad].reset_index(drop=True)
    # 5) rows out of chronological order: first isolated time spikes (also at step boundaries),
    #    then - only if this removes < 0.5 % of the rows - rows earlier than the running maximum
    t = df["TestTime"].to_numpy()
    n_ooo = 0
    if len(t) > 2:
        up = np.r_[False, (t[1:-1] > t[2:]) & (t[:-2] <= t[2:]), False]
        down = np.r_[False, (t[1:-1] < t[:-2]) & (t[2:] >= t[:-2]), False]
        spike = up | down
        n_ooo += int(spike.sum())
        df = df.loc[~spike].reset_index(drop=True)
        t = df["TestTime"].to_numpy()
    cm = np.maximum.accumulate(t) if len(t) else t
    ooo = np.r_[False, t[1:] < cm[:-1] - 1e-9] if len(t) else np.zeros(0, dtype=bool)
    if ooo.sum() <= 0.005 * len(t):
        n_ooo += int(ooo.sum())
        df = df.loc[~ooo].reset_index(drop=True)
    diag["n_rows_out_of_order"] = n_ooo
    t = df["TestTime"].to_numpy()
    diag["n_time_reversals"] = int(np.sum(np.diff(t) < 0)) if len(t) > 1 else 0
    diag["n_rows_used"] = int(len(df))
    # implausible temperatures (corrupted values) are set to NaN; the rows are kept
    if "Temp1" in df.columns:
        T = df["Temp1"].to_numpy(dtype=float)
        badT = ~np.isfinite(T) | (T < -20.0) | (T > 80.0)
        diag["n_temperature_invalid"] = int((badT & np.isfinite(T)).sum())
        df["Temp1"] = np.where(badT, np.nan, T)
    else:
        diag["n_temperature_invalid"] = 0
    return df.drop(columns=["Cyc"], errors="ignore"), diag


def read_record(zip_path: Path, member: str) -> pd.DataFrame:
    with zipfile.ZipFile(zip_path) as z:
        raw = load_table(z.read(member))
    df, diag = clean_record(raw)
    if "Temp1" not in df.columns:
        df["Temp1"] = np.nan
    # Some exports lack StepTime/Watthr (e.g. a truncated BoL record of G4 cell 18); they are
    # reconstructed per contiguous step: StepTime from TestTime, Amphr/Watthr by integration.
    if "StepTime" not in df.columns or "Watthr" not in df.columns or "Amphr" not in df.columns:
        step = df["Step"].to_numpy()
        seg = np.r_[0, np.cumsum(np.diff(step) != 0)]
        t = df["TestTime"].to_numpy()
        first_t = pd.Series(t).groupby(seg).transform("first").to_numpy()
        if "StepTime" not in df.columns:
            df["StepTime"] = t - first_t
        dt_h = np.r_[0.0, np.clip(np.diff(t), 0, None)] / 60.0
        I = df["Amps"].to_numpy()
        V = df["Volts"].to_numpy()
        new_seg = np.r_[True, seg[1:] != seg[:-1]]
        dt_h[new_seg] = 0.0
        if "Amphr" not in df.columns:
            df["Amphr"] = pd.Series(np.abs(I) * dt_h).groupby(seg).cumsum().to_numpy()
        if "Watthr" not in df.columns:
            df["Watthr"] = pd.Series(np.abs(I * V) * dt_h).groupby(seg).cumsum().to_numpy()
    df = df[KEEP_COLUMNS]
    df.attrs.update(diag)
    return df


# --------------------------------------------------------------------------------------------
# Segmentation
# --------------------------------------------------------------------------------------------

def segments(df: pd.DataFrame) -> pd.DataFrame:
    """Contiguous runs of a constant step number with summary statistics."""
    step = df["Step"].to_numpy()
    brk = np.flatnonzero(np.diff(step) != 0) + 1
    start = np.r_[0, brk]
    stop = np.r_[brk, len(df)] - 1
    t = df["TestTime"].to_numpy()
    I = df["Amps"].to_numpy()
    V = df["Volts"].to_numpy()
    T = df["Temp1"].to_numpy()
    ah = df["Amphr"].to_numpy()
    wh = df["Watthr"].to_numpy()
    cs = np.r_[0.0, np.cumsum(I)]
    n = stop - start + 1
    out = pd.DataFrame(dict(
        seg=np.arange(len(start)), step=step[start].astype(int), i0=start, i1=stop, n=n,
        t0=t[start], t1=t[stop], I_mean=(cs[stop + 1] - cs[start]) / n,
        V0=V[start], V1=V[stop], Ah=np.abs(ah[stop]), Wh=np.abs(wh[stop])))
    out["dur"] = out.t1 - out.t0
    out["I_min"] = np.minimum.reduceat(I, start)
    out["I_max"] = np.maximum.reduceat(I, start)
    # fraction of the samples at the set current of the C/24, C/2 and C/4 discharges (+-20 mA):
    # robust against single-sample excursions (e.g. a zero-current first sample of a step)
    for tag, i_set in (("C24", I_C24), ("C2", I_C2), ("C4", I_C4)):
        out[f"f_{tag}d"] = np.add.reduceat((np.abs(I + i_set) < 0.02).astype(float), start) / n
    out["f_C24c"] = np.add.reduceat((np.abs(I - I_C24) < 0.02).astype(float), start) / n
    out["f_C24c_over"] = np.add.reduceat((I > I_C24 + 0.012).astype(float), start) / n
    out["f_neg"] = np.add.reduceat((I < -1e-3).astype(float), start) / n
    dt = np.r_[np.diff(t), 0.0]
    dt[stop] = 0.0                                   # no gap across segment boundaries
    out["gap_max"] = np.maximum.reduceat(dt, start)  # largest sampling gap inside the segment [min]
    with np.errstate(all="ignore"):
        Tsum = np.add.reduceat(np.nan_to_num(T), start)
        Tcnt = np.add.reduceat(np.isfinite(T).astype(float), start)
        out["T_mean"] = np.where(Tcnt > 0, Tsum / np.maximum(Tcnt, 1), np.nan)
    out["kind"] = classify(out)
    return out


def classify(s: pd.DataFrame) -> np.ndarray:
    """Electrical signature of every segment.

    pocv_dis / pocv_ch : C/24 discharge to 2.5 V / C/24 charge to 4.2 V (a CV tail at 4.2 V is
                         allowed); at least 2 h so that strongly aged cells are still detected
    dis_C2 / dis_C4    : constant-current discharge at C/2 / C/4 lasting more than 45 s
    pulse_*            : 36 s pulses at -1.5 A, +1.5 A or -10 A
    """
    k = np.full(len(s), "other", dtype=object)
    I, dur = s.I_mean.to_numpy(), s.dur.to_numpy()
    Imin, Imax = s.I_min.to_numpy(), s.I_max.to_numpy()
    V1 = s.V1.to_numpy()
    rest = (np.abs(Imin) < 1e-3) & (np.abs(Imax) < 1e-3)
    k[rest] = "rest"
    near = lambda x, v, tol: np.abs(x - v) < tol
    pocv_d = near(I, -I_C24, 0.012) & near(Imin, -I_C24, 0.02) & near(Imax, -I_C24, 0.02) & (dur > 120) & (V1 < 2.6)
    pocv_c = near(Imax, I_C24, 0.012) & (Imin >= -1e-3) & (I > 0.08) & (dur > 120) & (V1 > 4.15)
    dis_c2 = near(Imin, -I_C2, 0.02) & near(Imax, -I_C2, 0.02) & (dur > 0.75)
    dis_c4 = near(Imin, -I_C4, 0.02) & near(Imax, -I_C4, 0.02) & (dur > 5)
    ch = (Imax > 0.04) & (Imin >= -1e-3) & (dur > 5)
    if "f_C24d" in s:
        # robust variants: >= 99.5 % (C/24) or 99 % (C/2, C/4) of the samples at the set current, so
        # that single-sample excursions (e.g. a zero-current first sample) do not hide a test
        f = {c: s[c].to_numpy() for c in ("f_C24d", "f_C2d", "f_C4d", "f_C24c", "f_C24c_over", "f_neg")}
        pocv_d |= near(I, -I_C24, 0.012) & (f["f_C24d"] >= 0.995) & (dur > 120) & (V1 < 2.6)
        pocv_c |= (f["f_C24c"] >= 0.5) & (f["f_C24c_over"] <= 0.005) & (f["f_neg"] <= 0.005) & (I > 0.08) \
            & (dur > 120) & (V1 > 4.15)
        dis_c2 |= near(I, -I_C2, 0.03) & (f["f_C2d"] >= 0.99) & (dur > 0.75)
        dis_c4 |= near(I, -I_C4, 0.03) & (f["f_C4d"] >= 0.99) & (dur > 5)
        ch |= (I > 0.04) & (f["f_neg"] <= 0.005) & (dur > 5)
    pulse = (dur > 0.5) & (dur < 0.7) & (np.abs(I) > 1.4)
    k[ch] = "charge"
    k[dis_c4] = "dis_C4"
    k[dis_c2] = "dis_C2"
    k[pocv_d] = "pocv_dis"
    k[pocv_c] = "pocv_ch"
    k[pulse] = np.where(I[pulse] < -5, "pulse_10A", np.where(I[pulse] < 0, "pulse_dis", "pulse_ch"))
    return k


# --------------------------------------------------------------------------------------------
# RPT extraction
# --------------------------------------------------------------------------------------------

PULSE_TIMES_S = (0.05, 1.0, 10.0, 30.0)
SOC_LEVELS = (80, 50, 20)


def _pulse_resistance(df: pd.DataFrame, seg_row, prev_row) -> dict:
    i0, i1 = int(seg_row.i0), int(seg_row.i1)
    st = df["StepTime"].to_numpy()[i0:i1 + 1] * 60.0
    V = df["Volts"].to_numpy()[i0:i1 + 1]
    I = df["Amps"].to_numpy()[i0:i1 + 1]
    V_pre = float(df["Volts"].to_numpy()[int(prev_row.i1)]) if prev_row is not None else np.nan
    I_p = float(np.median(I))
    out = dict(V_pre=V_pre, I_pulse=I_p, pulse_duration_s=float(st[-1]), V_end=float(V[-1]),
               V_min=float(V.min()), V_max=float(V.max()))
    out["t_first_sample_s"] = float(st[0])
    for ts in PULSE_TIMES_S:
        if ts < st[0]:
            # the first sample may be logged a few milliseconds after the nominal evaluation time
            out[f"R_{ts:g}s"] = (V_pre - V[0]) / -I_p if st[0] - ts <= 0.1 else np.nan
        elif ts <= st[-1] + 1e-9:
            out[f"R_{ts:g}s"] = (V_pre - np.interp(ts, st, V)) / -I_p
        else:
            out[f"R_{ts:g}s"] = np.nan
    return out


def _curve(df: pd.DataFrame, row, n_points: int = 600, cc_only: bool = False) -> pd.DataFrame:
    """Voltage versus transferred charge for a constant-current segment, resampled uniformly in Q.
    With ``cc_only`` the constant-voltage tail (|I| < 90 % of the median current) is excluded."""
    i0, i1 = int(row.i0), int(row.i1)
    t = df["TestTime"].to_numpy()[i0:i1 + 1] / 60.0
    I = df["Amps"].to_numpy()[i0:i1 + 1]
    V = df["Volts"].to_numpy()[i0:i1 + 1]
    if cc_only:
        keep = np.abs(I) >= 0.9 * np.median(np.abs(I))
        last = np.flatnonzero(keep)[-1] if keep.any() else len(I) - 1
        t, I, V = t[:last + 1], I[:last + 1], V[:last + 1]
    q = np.r_[0.0, np.cumsum(0.5 * (np.abs(I[1:]) + np.abs(I[:-1])) * np.diff(t))]
    keep = np.r_[True, np.diff(q) > 0]
    q, V = q[keep], V[keep]
    grid = np.linspace(0.0, q[-1], n_points)
    return pd.DataFrame(dict(Q=grid, V=np.interp(grid, q, V)))


@dataclass
class FileResult:
    rpts: pd.DataFrame
    pulses: pd.DataFrame
    curves: pd.DataFrame
    cycles: pd.DataFrame
    summary: dict


V_REST_CAPACITY_TEST = 4.0   # permissive; the QC stage requires >= 4.10 V (full charge confirmed)


def _capacity_tests(s: pd.DataFrame) -> list[int]:
    """C/2 discharges to the lower cut-off that start from a rested charged state (the preceding
    segment is a rest of >= 50 min ending at an open-circuit voltage >= 4.0 V). Whether the charge
    was complete is decided in the QC stage from the recorded rest voltage and charge end current."""
    kinds = s.kind.to_numpy()
    out = []
    for j in np.flatnonzero(kinds == "dis_C2"):
        if j == 0 or s.V1.iat[j] >= 2.55:
            continue
        if kinds[j - 1] == "rest" and s.dur.iat[j - 1] >= 50 and s.V1.iat[j - 1] >= V_REST_CAPACITY_TEST:
            out.append(int(j))
    return out


def extract_file(df: pd.DataFrame) -> FileResult:
    """Extract RPT features, pulse resistances, pOCV curves and profile cycles from one record."""
    s = segments(df)
    t = df["TestTime"].to_numpy()
    I = df["Amps"].to_numpy()
    dt_h = np.clip(np.diff(t), 0.0, None) / 60.0
    Ih = 0.5 * (I[1:] + I[:-1])
    cum_ah = np.r_[0.0, np.cumsum(np.abs(Ih) * dt_h)]               # total throughput within the file
    cum_ah_dis = np.r_[0.0, np.cumsum(np.clip(-Ih, 0, None) * dt_h)]  # discharge throughput
    cum_signed = np.r_[0.0, np.cumsum(Ih * dt_h)]                    # net charge (+ = charge)
    a = df.attrs
    summary = dict(
        n_rows=len(df), duration_min=float(t.max()) if len(t) else 0.0,
        duration_increments_min=float(np.sum(dt_h) * 60.0), t_start_min=float(t[0]) if len(t) else np.nan,
        Ah_dis=float(np.sum(np.clip(-Ih, 0, None) * dt_h)), Ah_ch=float(np.sum(np.clip(Ih, 0, None) * dt_h)),
        has_temperature=bool(np.isfinite(df["Temp1"]).any()),
        T_mean=float(np.nanmean(df["Temp1"])) if np.isfinite(df["Temp1"]).any() else np.nan,
        T_max=float(np.nanmax(df["Temp1"])) if np.isfinite(df["Temp1"]).any() else np.nan,
        dt_median_s=float(np.median(np.diff(t)) * 60.0) if len(t) > 1 else np.nan,
        gap_max_min=float(np.max(np.diff(t))) if len(t) > 1 else np.nan,
        n_segments=len(s), first_step_time_min=float(df["StepTime"].iloc[0]),
        **{k: a.get(k) for k in ("n_rows_raw", "n_rows_sentinel", "n_rows_nonfinite", "n_rows_implausible",
                                 "n_rows_isolated_corrupt", "n_rows_out_of_order", "n_time_reversals", "n_rows_used",
                                 "Ah_dis_sentinel", "Ah_ch_sentinel", "temperature_column", "missing_columns",
                                 "n_temperature_invalid")})
    kinds = s.kind.to_numpy()
    rpt_rows, pulse_rows, curve_rows = [], [], []
    cap_tests = _capacity_tests(s)
    used_caps = set()

    def pulse_blocks(start_seg: int, ref_idx: int, Q_c2: float, Q_c24: float, anchor: int) -> int:
        """Pulses within 15 h after ``start_seg``; nominal SoC from charge accounting relative to
        the full state at row ``ref_idx`` (SoC = 1 - net discharged charge / C/2 capacity)."""
        t_lim = s.t1.iat[start_seg] + 15 * 60
        block, last_adjust, n = -1, False, 0
        for j in range(start_seg + 1, len(s)):
            if s.t0.iat[j] > t_lim or kinds[j] in ("pocv_dis",):
                break
            kj = kinds[j]
            if kj not in ("pulse_dis", "pulse_ch", "pulse_10A"):
                if kj == "dis_C2":
                    last_adjust = True
                continue
            r = s.iloc[j]
            if kj == "pulse_dis" and (block < 0 or last_adjust):
                block += 1
                last_adjust = False
            prev = s.iloc[j - 1] if j > 0 else None
            pr = _pulse_resistance(df, r, prev)
            net_dis = float(cum_signed[ref_idx] - cum_signed[int(r.i0)])
            soc = 1.0 - net_dis / Q_c2 if np.isfinite(Q_c2) and Q_c2 > 0 else np.nan
            soc24 = 1.0 - net_dis / Q_c24 if np.isfinite(Q_c24) and Q_c24 > 0 else np.nan
            nominal = np.nan
            for lev in SOC_LEVELS:
                if np.isfinite(soc) and abs(soc - lev / 100) < 0.08:
                    nominal = lev
            valid = bool(pr["pulse_duration_s"] >= 35.0 and np.isfinite(nominal)
                         and prev is not None and prev.kind == "rest" and prev.dur >= 25)
            pr.update(anchor_seg=int(anchor), block=block, soc_nominal=nominal, soc_est=soc, soc_est_c24=soc24,
                      pulse_valid=valid, pulse_kind=kj, rest_before_min=float(prev.dur) if prev is not None else np.nan,
                      T_pulse=float(r.T_mean), t_pulse_min=float(r.t0))
            pulse_rows.append(pr)
            n += 1
        return n

    def cap_record(c2: int | None) -> dict:
        if c2 is None:
            return dict(c2_seg=-1, Q_C2=np.nan, E_C2=np.nan, V0_C2=np.nan, T_C2=np.nan, dur_C2_min=np.nan,
                        V_rest_before_C2=np.nan, gap_max_C2_min=np.nan, I_end_charge_before_C2=np.nan,
                        dur_charge_before_C2=np.nan)
        C = s.iloc[c2]
        # the charge preceding the rest (CC-CV to 4.2 V with C/60 cut-off when complete)
        jc = c2 - 2
        chg_ok = jc >= 0 and kinds[jc] in ("charge", "pocv_ch")
        return dict(c2_seg=int(c2), Q_C2=float(C.Ah), E_C2=float(C.Wh), V0_C2=float(C.V0), T_C2=float(C.T_mean),
                    dur_C2_min=float(C.dur), V_rest_before_C2=float(s.V1.iat[c2 - 1]), gap_max_C2_min=float(C.gap_max),
                    I_end_charge_before_C2=float(s.I_min.iat[jc]) if chg_ok else np.nan,
                    dur_charge_before_C2=float(s.dur.iat[jc]) if chg_ok else np.nan)

    # (a) full RPTs anchored on the C/24 discharge
    for a_ in np.flatnonzero(kinds == "pocv_dis"):
        A = s.iloc[a_]
        prev_anchor = max([x for x in np.flatnonzero(kinds == "pocv_dis") if x < a_], default=-1)
        cands = [c for c in cap_tests if prev_anchor < c < a_ and a_ - c <= 12]
        c2 = cands[-1] if cands else None
        if c2 is not None:
            used_caps.add(c2)
        rec = dict(anchor_seg=int(a_), rpt_type="full", t_pocv_dis_min=float(A.t0), Q_C24_dis=float(A.Ah),
                   E_C24_dis=float(A.Wh), T_pocv=float(A.T_mean), gap_max_pocv_min=float(A.gap_max), **cap_record(c2))
        if c2 is not None:
            C = s.iloc[c2]
            rec.update(t_rpt_min=float(C.t0), gap_c2_to_pocv_min=float(A.t0 - C.t1),
                       Ah_before_rpt=float(cum_ah[int(C.i0)]), Ah_dis_before_rpt=float(cum_ah_dis[int(C.i0)]))
            curve_rows.append(_curve(df, C).assign(anchor_seg=int(a_), branch="C2_dis"))
        else:
            rec.update(t_rpt_min=float(A.t0), gap_c2_to_pocv_min=np.nan,
                       Ah_before_rpt=float(cum_ah[int(A.i0)]), Ah_dis_before_rpt=float(cum_ah_dis[int(A.i0)]))
        curve_rows.append(_curve(df, A).assign(anchor_seg=int(a_), branch="pocv_dis"))
        ch = None
        for j in range(a_ + 1, min(a_ + 4, len(s))):
            if kinds[j] == "pocv_ch":
                ch = j
                break
        if ch is not None:
            P = s.iloc[ch]
            rec.update(Q_C24_ch=float(P.Ah), E_C24_ch=float(P.Wh), gap_max_pocv_ch_min=float(P.gap_max))
            curve_rows.append(_curve(df, P, cc_only=True).assign(anchor_seg=int(a_), branch="pocv_ch"))
            rec["n_pulses"] = pulse_blocks(ch, int(P.i1), rec["Q_C2"], float(A.Ah), a_)
        else:
            rec.update(Q_C24_ch=np.nan, E_C24_ch=np.nan, gap_max_pocv_ch_min=np.nan, n_pulses=0)
        rpt_rows.append(rec)

    # (b) pulse-only RPTs: capacity test followed by pulse blocks without a C/24 test
    for c2 in cap_tests:
        if c2 in used_caps:
            continue
        nxt = [j for j in range(c2 + 1, min(c2 + 11, len(s))) if kinds[j] in ("pulse_dis", "pocv_dis")]
        if not nxt or kinds[nxt[0]] != "pulse_dis" or s.t0.iat[nxt[0]] - s.t1.iat[c2] > 10 * 60:
            continue
        # full state: end of the last charge to >= 4.15 V between the capacity test and the pulses
        chg = [j for j in range(c2 + 1, nxt[0]) if kinds[j] in ("charge", "pocv_ch") and s.V1.iat[j] >= 4.15]
        if not chg:
            continue
        C = s.iloc[c2]
        rec = dict(anchor_seg=int(c2), rpt_type="pulse_only", t_pocv_dis_min=np.nan, Q_C24_dis=np.nan, E_C24_dis=np.nan,
                   T_pocv=np.nan, gap_max_pocv_min=np.nan, **cap_record(c2), t_rpt_min=float(C.t0),
                   gap_c2_to_pocv_min=np.nan, Ah_before_rpt=float(cum_ah[int(C.i0)]),
                   Ah_dis_before_rpt=float(cum_ah_dis[int(C.i0)]), Q_C24_ch=np.nan, E_C24_ch=np.nan,
                   gap_max_pocv_ch_min=np.nan)
        curve_rows.append(_curve(df, C).assign(anchor_seg=int(c2), branch="C2_dis"))
        rec["n_pulses"] = pulse_blocks(chg[-1], int(s.i1.iat[chg[-1]]), rec["Q_C2"], np.nan, c2)
        rpt_rows.append(rec)

    # profile cycles: every full CC discharge (C/2 or C/4) to the lower cut-off
    cyc_mask = np.isin(kinds, ["dis_C2", "dis_C4"]) & (s.V1.to_numpy() < 2.55) & (s.dur.to_numpy() > 30)
    cycles = s.loc[cyc_mask, ["seg", "i0", "t0", "t1", "dur", "I_mean", "V0", "V1", "Ah", "Wh", "T_mean", "kind",
                              "gap_max"]].copy()
    rpt_c2 = {r["c2_seg"] for r in rpt_rows if r.get("c2_seg", -1) >= 0}
    cycles["is_rpt"] = cycles.seg.isin(rpt_c2)
    cycles["Ah_before"] = cum_ah[cycles.i0.to_numpy().astype(int)]
    cycles["Ah_dis_before"] = cum_ah_dis[cycles.i0.to_numpy().astype(int)]
    cycles = cycles.drop(columns="i0")
    curves = pd.concat(curve_rows, ignore_index=True) if curve_rows else pd.DataFrame(columns=["Q", "V", "anchor_seg", "branch"])
    rpts = pd.DataFrame(rpt_rows)
    if len(rpts):
        rpts = rpts.sort_values("t_rpt_min").reset_index(drop=True)
    return FileResult(rpts, pd.DataFrame(pulse_rows), curves, cycles.reset_index(drop=True), summary)


# --------------------------------------------------------------------------------------------
# Batch processing with per-file cache (checkpointing)
# --------------------------------------------------------------------------------------------

CACHE = DATA_CACHE / "oxford"


def _cache_paths(row) -> dict:
    stem = f"{row.cell_id}__{row.file_label.replace(' ', '')}__{row.crc32}__{EXTRACTION_VERSION}"
    d = CACHE / row.cell_id
    return {k: d / f"{stem}.{k}.parquet" for k in ("rpts", "pulses", "curves", "cycles")} | {"summary": d / f"{stem}.summary.json"}


def process_member(row, root: Path = RAW_OXFORD, overwrite: bool = False) -> dict:
    paths = _cache_paths(row)
    if not overwrite and all(p.exists() for p in paths.values()):
        return json.loads(paths["summary"].read_text())
    df = read_record(root / row.zip, row.member)
    res = extract_file(df)
    paths["summary"].parent.mkdir(parents=True, exist_ok=True)
    for key in ("rpts", "pulses", "curves", "cycles"):
        getattr(res, key).to_parquet(paths[key], index=False)
    summary = dict(res.summary, cell_id=row.cell_id, member=row.member, zip=row.zip, crc32=row.crc32,
                   n_rpt=int(len(res.rpts)), n_cycles=int(len(res.cycles)))
    paths["summary"].write_text(json.dumps(summary, indent=1))
    return summary


def record_overlap(prev_cycles: pd.DataFrame, cycles: pd.DataFrame, ah_tol: float = 1e-9,
                   dur_tol: float = 1e-6) -> dict | None:
    """Detect a duplicated export: cycling segments of a record that are identical (charge, energy
    and duration equal to floating-point precision) to segments of the preceding record of the cell.

    Returns the start of the record on the clock of the preceding record (``shift_min``), the
    corresponding charge-throughput shift (``shift_Ah``), the number of identical segments and the
    largest deviation of the individual time shifts, or None if no segment is shared."""
    if prev_cycles is None or not len(prev_cycles) or not len(cycles):
        return None
    P = prev_cycles[["t0", "dur", "Ah", "Wh", "Ah_before"]].to_numpy(float)
    C = cycles[["t0", "dur", "Ah", "Wh", "Ah_before"]].to_numpy(float)
    shifts = []
    for c in C:
        m = np.flatnonzero((np.abs(P[:, 2] - c[2]) < ah_tol) & (np.abs(P[:, 3] - c[3]) < ah_tol)
                           & (np.abs(P[:, 1] - c[1]) < dur_tol))
        if len(m) == 1:
            shifts.append((P[m[0], 0] - c[0], P[m[0], 4] - c[4]))
    if not shifts:
        return None
    S = np.array(shifts)
    st, sa = float(np.median(S[:, 0])), float(np.median(S[:, 1]))
    return dict(shift_min=st, shift_Ah=sa, n_identical=len(S), max_dev_min=float(np.max(np.abs(S[:, 0] - st))))


def load_cached(inv: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Concatenate the cached per-file results in chronological order of every cell.

    The time offset of a record is the end of the cell's timeline so far, i.e. the summed durations
    (elapsed time from the start of the record's procedure to its last valid sample) of the earlier
    records; idle intervals between records are not documented in the dataset and are not added.
    The charge-throughput offset includes the estimated throughput of sentinel rows (see
    ``clean_record``). Some records are duplicated exports that repeat the end of the preceding
    record (identical segments, :func:`record_overlap`): their offset is taken from the identical
    segments and their duplicated part (RPTs, pulses, curves and cycles before the end of the
    preceding record) is dropped, so that every measurement enters the tables once."""
    out = {k: [] for k in ("rpts", "pulses", "curves", "cycles", "files")}
    sel = inv["use"] if "use" in inv else ~inv.parse_error
    for cid, g in inv[sel].groupby("cell_id", sort=True):
        t_end = ah_end = 0.0
        prev = None             # (cycles, t_offset, Ah_offset) of the preceding record
        for _, row in g.sort_values("order").iterrows():
            p = _cache_paths(row)
            if not p["summary"].exists():
                continue
            summ = json.loads(p["summary"].read_text())
            data = {key: pd.read_parquet(p[key]) for key in ("rpts", "pulses", "curves", "cycles")}
            ov = record_overlap(prev[0], data["cycles"]) if prev is not None else None
            if ov is not None:
                t_offset, ah_offset = prev[1] + ov["shift_min"], prev[2] + ov["shift_Ah"]
                dup_until = t_end - t_offset          # local time up to which the record repeats earlier data
            else:
                t_offset, ah_offset, dup_until = t_end, ah_end, 0.0
            info = dict(cell_id=cid, group=row.group, cell=row.cell, part=row.part, file_label=row.file_label,
                        file_index=row.file_index, order=row.order, name_corrected=bool(row.get("name_corrected", False)),
                        t_offset_min=t_offset, Ah_offset=ah_offset)
            ah_file = summ["Ah_dis"] + summ["Ah_ch"] + (summ.get("Ah_dis_sentinel") or 0.0) + (summ.get("Ah_ch_sentinel") or 0.0)
            ovinfo = dict(overlap_min=max(dup_until, 0.0), overlap_identical_segments=(ov or {}).get("n_identical", 0),
                          overlap_shift_dev_min=(ov or {}).get("max_dev_min", np.nan))
            if dup_until > 0:
                tol = 1e-6
                r = data["rpts"]
                drop_anchor = set(r.loc[r.t_rpt_min < dup_until - tol, "anchor_seg"]) if len(r) else set()
                ovinfo["n_rpt_duplicated"] = len(drop_anchor)
                if len(r):
                    data["rpts"] = r[~r.anchor_seg.isin(drop_anchor)]
                if len(data["curves"]):
                    data["curves"] = data["curves"][~data["curves"].anchor_seg.isin(drop_anchor)]
                if len(data["pulses"]):
                    data["pulses"] = data["pulses"][data["pulses"].t_pulse_min >= dup_until - tol]
                if len(data["cycles"]):
                    data["cycles"] = data["cycles"][data["cycles"].t0 >= dup_until - tol]
            else:
                ovinfo["n_rpt_duplicated"] = 0
            out["files"].append(dict(info, **ovinfo, **{k: v for k, v in summ.items() if k not in info}))
            for key, d in data.items():
                if len(d):
                    d = d.copy()
                    for k2, v2 in info.items():
                        d[k2] = v2
                    out[key].append(d)
            prev = (pd.read_parquet(p["cycles"]), t_offset, ah_offset)
            t_end = max(t_end, t_offset + summ["duration_min"])
            ah_end = max(ah_end, ah_offset + ah_file)
    tables = {k: (pd.concat(v, ignore_index=True) if v else pd.DataFrame()) for k, v in out.items() if k != "files"}
    tables["files"] = pd.DataFrame(out["files"])
    return tables
