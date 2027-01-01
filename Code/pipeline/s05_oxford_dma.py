"""Stage 5 - Oxford: degradation-mode analysis (electrode balancing) of every valid RPT.

Model and conventions: see :mod:`epepd.electrochem.dma` and :mod:`epepd.electrochem.ocp`.
Primary configuration: mean of the C/24 discharge and charge curves, branch-averaged electrode
potentials from the harvested half cells, fit window 0-90 % of the discharge capacity (the last
10 % is excluded because the full-cell half-hysteresis there exceeds 50-300 mV, i.e. the curve is
dominated by kinetics rather than thermodynamics). Sensitivity configurations: window 0-95 % and
0-100 %.

Outputs: Results/oxford/dma_fits.parquet, dma_identifiability.csv, dma_bootstrap.csv,
         Data/Processed/oxford_half_cell_ocp.csv, Data/Processed/oxford_dma.parquet
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from joblib import Parallel, delayed  # noqa: E402
from scipy.optimize import least_squares  # noqa: E402

from epepd.config import DATA_PROCESSED, RESULTS, ensure_dirs, rng  # noqa: E402
from epepd.electrochem import dma, ocp  # noqa: E402

OUT = RESULTS / "oxford"
WINDOWS = {"w90": (0.0, 0.90), "w95": (0.0, 0.95), "w100": (0.0, 1.0)}


def _model():
    raw = ocp.load_raw()
    br = ocp.build_branches(raw)
    return br, dma.ElectrodeBalance(br["pe_avg"].interpolant(), br["ne_avg"].interpolant(), "dis")


def _starts(prev):
    if prev is None:
        return None
    x = np.array(prev)
    return [x, x + [0.01, 0.0, 0.0, 0.0], x + [0.0, -0.01, 0.01, 0.0], x + [0.0, 0.0, -0.005, 0.01]]


def fit_cell(cell_id: str, curves: pd.DataFrame, rpt_keys: pd.DataFrame) -> list[dict]:
    _, M = _model()
    rows = []
    prev = {k: None for k in WINDOWS}
    for _, k in rpt_keys.iterrows():
        g = curves[(curves.file_label == k.file_label) & (curves.anchor_seg == k.anchor_seg)]
        gd, gc = g[g.branch == "pocv_dis"], g[g.branch == "pocv_ch"]
        if len(gd) < 50 or len(gc) < 50:
            continue
        Q, V, hh = ocp.mean_pocv(gd.Q.to_numpy(), gd.V.to_numpy(), gc.Q.to_numpy(), gc.V.to_numpy())
        for wtag, win in WINDOWS.items():
            r = dma.fit_pocv(Q, V, M, x0_list=_starts(prev[wtag]), q_window=win)
            if prev[wtag] is not None and r.rmse_mV > 2.0 * max(rows[-len(WINDOWS)]["rmse_mV"], 3.0):
                r = dma.fit_pocv(Q, V, M, q_window=win)            # fall back to the full multi-start
            prev[wtag] = [r.s_p0, r.s_p1, r.s_n0, r.s_n1]
            d = r.as_dict()
            rows.append(dict(cell_id=cell_id, file_label=k.file_label, anchor_seg=int(k.anchor_seg), t_days=k.t_days,
                             window=wtag, half_hyst_mid_mV=float(np.median(hh[(Q > 0.2 * Q[-1]) & (Q < 0.8 * Q[-1])]) * 1e3),
                             **d))
    return rows


def profile_likelihood(Q, V, M, base: dma.DMAResult, win=(0.0, 0.9), rel=np.linspace(-0.06, 0.06, 13)) -> list[dict]:
    """Profile of the fit RMSE when C_p, C_n or n_Li is fixed at a relative offset from the optimum."""
    Q = np.asarray(Q)
    m = Q <= win[1] * Q[-1]
    Qf, Vf = Q[m], np.asarray(V)[m]
    Q_end = float(Q[-1])
    x_opt = np.array([base.s_p0, base.s_p1, base.s_n0, base.s_n1])
    out = []
    for name in ("C_p", "C_n", "n_Li"):
        for d in rel:
            target = getattr(base, name) * (1 + d)

            def resid(x):
                ends = x
                Cp, Cn, nLi = dma.ElectrodeBalance.to_physical(ends, Q_end, "dis")
                val = {"C_p": Cp, "C_n": Cn, "n_Li": nLi}[name]
                pen = 50.0 * (val - target) / target          # stiff penalty enforces the constraint
                return np.r_[M.voltage(Qf, ends, Q_end) - Vf, pen * np.sqrt(len(Qf)) * 0.01]

            r = least_squares(resid, x_opt, bounds=([dma.S_MIN, 0.3, dma.S_MIN, 0.3], [0.7, dma.S_MAX, 0.7, dma.S_MAX]),
                              x_scale="jac", max_nfev=400)
            Cp, Cn, nLi = dma.ElectrodeBalance.to_physical(r.x, Q_end, "dis")
            rm = float(np.sqrt(np.mean((M.voltage(Qf, r.x, Q_end) - Vf) ** 2)) * 1e3)
            out.append(dict(parameter=name, rel_offset=float(d), achieved=float({"C_p": Cp, "C_n": Cn, "n_Li": nLi}[name] / getattr(base, name) - 1),
                            rmse_mV=rm))
    return out


def main(workers: int = 4):
    ensure_dirs()
    OUT.mkdir(parents=True, exist_ok=True)
    br, M = _model()
    ocp.branches_table(br).to_csv(DATA_PROCESSED / "oxford_half_cell_ocp.csv", index=False)
    rpt = pd.read_parquet(DATA_PROCESSED / "oxford_rpt.parquet")
    curves = pd.read_parquet(DATA_PROCESSED / "oxford_curves.parquet")
    rpt = rpt[rpt.valid].sort_values(["cell_id", "t_days"])
    jobs = []
    for cid, g in rpt.groupby("cell_id"):
        jobs.append((cid, curves[curves.cell_id == cid][["file_label", "anchor_seg", "branch", "Q", "V"]],
                     g[["file_label", "anchor_seg", "t_days"]]))
    res = Parallel(n_jobs=workers, verbose=2)(delayed(fit_cell)(*j) for j in jobs)
    fits = pd.DataFrame([r for rr in res for r in rr])
    # degradation modes relative to the first RPT of each cell (cell-specific reference) and
    # relative to the dataset median of first RPTs (common reference)
    out = []
    for (cid, w), g in fits.groupby(["cell_id", "window"]):
        g = g.sort_values("t_days").copy()
        ref = g.iloc[0]
        g["LLI"] = 1 - g.n_Li / ref.n_Li
        g["LAM_PE"] = 1 - g.C_p / ref.C_p
        g["LAM_NE"] = 1 - g.C_n / ref.C_n
        out.append(g)
    fits = pd.concat(out, ignore_index=True)
    common = fits[fits.window == "w90"].groupby("cell_id").head(1)[["C_p", "C_n", "n_Li"]].median()
    fits["n_Li_rel"] = fits.n_Li / common.n_Li
    fits["C_p_rel"] = fits.C_p / common.C_p
    fits["C_n_rel"] = fits.C_n / common.C_n
    fits.to_parquet(OUT / "dma_fits.parquet", index=False)
    prim = fits[fits.window == "w90"].drop(columns="window")
    prim.to_parquet(DATA_PROCESSED / "oxford_dma.parquet", index=False)

    # window sensitivity of the degradation modes at the last RPT of each cell
    piv = fits.groupby(["cell_id", "window"]).tail(1).pivot_table(index="cell_id", columns="window",
                                                                   values=["LLI", "LAM_PE", "LAM_NE", "rmse_mV"])
    piv.to_csv(OUT / "dma_window_sensitivity.csv")

    # identifiability: profile likelihoods on the first and last RPT of one cell per group
    ident, boots = [], []
    gen = rng("oxford_dma_block_bootstrap")
    for gid, gg in rpt.groupby("group"):
        cid = sorted(gg.cell_id.unique())[0]
        g = rpt[rpt.cell_id == cid]
        for which, k in (("first", g.iloc[0]), ("last", g.iloc[-1])):
            cv = curves[(curves.cell_id == cid) & (curves.file_label == k.file_label) & (curves.anchor_seg == k.anchor_seg)]
            gd, gc = cv[cv.branch == "pocv_dis"], cv[cv.branch == "pocv_ch"]
            if len(gd) < 50 or len(gc) < 50:
                continue
            Q, V, _ = ocp.mean_pocv(gd.Q.to_numpy(), gd.V.to_numpy(), gc.Q.to_numpy(), gc.V.to_numpy())
            base = dma.fit_pocv(Q, V, M, q_window=WINDOWS["w90"])
            for r in profile_likelihood(Q, V, M, base):
                ident.append(dict(group=gid, cell_id=cid, rpt=which, rmse_opt=base.rmse_mV, **r))
            m = Q <= 0.9 * Q[-1]
            bb = dma.block_bootstrap_fit(Q[m], V[m], M, dma.fit_pocv(Q[m], V[m], M), n_boot=40, rng=gen)
            boots.append(dict(group=gid, cell_id=cid, rpt=which, C_p_sd_rel=float(bb[:, 0].std() / bb[:, 0].mean()),
                              C_n_sd_rel=float(bb[:, 1].std() / bb[:, 1].mean()), n_Li_sd_rel=float(bb[:, 2].std() / bb[:, 2].mean())))
    pd.DataFrame(ident).to_csv(OUT / "dma_identifiability.csv", index=False)
    pd.DataFrame(boots).to_csv(OUT / "dma_bootstrap.csv", index=False)
    print(prim.groupby("cell_id").tail(1)[["cell_id", "t_days", "LLI", "LAM_PE", "LAM_NE", "rmse_mV", "max_abs_corr"]].round(4).to_string())
    print(pd.DataFrame(boots).round(4).to_string())


if __name__ == "__main__":
    main()
