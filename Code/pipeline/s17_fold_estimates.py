"""Stage 17 (fold estimates) - population quantities estimated from training groups only.

The stochastic benchmark (stage 21) and the real-cell check of the predictive-ambiguity analysis
(stage 18) predict the measured futures of held-out Oxford groups. Every population quantity they use
is re-estimated here without the cells of an exclusion set S, so that no quantity used for a held-out
prediction depends on the held-out cells:

    ROM parameters          selected structure of stage 14 (same calibration, starts STARTS[:2], and
                            the state resistance law)
    observation model       SPM-R variant of stage 8 (pre-knee full RPTs)
    cell multipliers        u_s, u_l, u_r of the training cells refitted with the fold ROM (stage 17)
    heterogeneity cov.      method-of-moments covariance of stage 17 (groups 5 and 6 excluded as there)
    between-group cov.      protocol-level covariance of stage 18 (group means minus within/n)
    measurement noise       interpolation residuals of q, r, e and the co-test correlation (stage 17)
    diagnostic noise SD     interpolation noise of the diagnostics (stage 11, with the DMA bootstrap floor)

Exclusion sets: the empty set (all cells; reproduces the full-data estimates, a check), every group of the real-cell check alone (1-4, 6-10), and every pair of these groups
(the inner folds of the group-wise conformal calibration of stage 18 and the cross-group records of
stage 21). Single-group sets reuse the leave-one-group-out ROM and observation parameters already
fitted in stages 14 and 8 (same definition, same data).

Outputs (Results/heterogeneity/folds): fold_<S>.json (S = groups joined by '-'), noise_<S>.csv,
folds_summary.csv
"""
from __future__ import annotations

import json
import os
import sys
import time
from itertools import combinations
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from joblib import Parallel, delayed  # noqa: E402

import s08_observation_model as s08  # noqa: E402
import s11_oxford_state_ambiguity as s11  # noqa: E402
import s14_rom_calibration as s14  # noqa: E402
import s17_heterogeneity_replicates as s17  # noqa: E402
from epepd.config import RESULTS, ensure_dirs  # noqa: E402
from epepd.electrochem import degradation as dg  # noqa: E402
from epepd.electrochem import rom  # noqa: E402
from epepd.electrochem import rom_validation as rv  # noqa: E402

OUT = RESULTS / "heterogeneity" / "folds"
GROUPS = (1, 2, 3, 4, 6, 7, 8, 9, 10)
DIAG = ["q", "dR", "v", "k24", "nLi", "Cp", "Cn"]
N_JOBS = max(1, min(14, (os.cpu_count() or 2) - 2))
MULT_COLS = ["log_us", "log_ul", "log_ur"]


def log(msg: str) -> None:
    print(msg, flush=True)


def fold_key(S) -> str:
    return "-".join(str(int(g)) for g in sorted(S)) or "none"


def load_fold(S) -> dict:
    """Fold estimates of exclusion set S (as written by this stage); noise residuals as arrays."""
    k = fold_key(S)
    f = json.loads((OUT / f"fold_{k}.json").read_text())
    nz = pd.read_csv(OUT / f"noise_{k}.csv")
    f["noise"] = {c: nz[c].dropna().to_numpy() for c in ("q", "r", "e")}
    return f


def rom_fold(S, cells, sigma, names) -> tuple[str, dict]:
    tr = [c for c in cells if c.group not in S]
    p_S, res_S, costs = rom.calibrate(tr, sigma, names, s14.STARTS[:2])
    coefs = rom.fit_resistance(tr, p_S, "state")
    return fold_key(S), dict(params=p_S.to_dict(), cost=float(res_S.cost), starts=costs,
                             resistance={"state": coefs.tolist()})


def obs_fold(S, d, cv, P) -> tuple[str, dict]:
    p_S, _ = s08.calibrate(d[~d.group.isin(S)], cv, P, s08.VARIANTS["SPM-R"])
    return fold_key(S), p_S


def mult_fold(S, cells, rom_S: dict, sigma) -> tuple[str, pd.DataFrame]:
    p = dg.Params(**rom_S["params"])
    rho = np.array(rom_S["resistance"]["state"])
    rows = [s17.fit_cell(c, p, sigma, rho) for c in cells if c.group not in S]
    return fold_key(S), pd.DataFrame(rows)


def between_cov(info: dict, M: pd.DataFrame) -> np.ndarray:
    gm = pd.DataFrame(info["group_means"]).T[MULT_COLS].astype(float)
    n_g = M[M.group.isin([int(g) for g in gm.index])].groupby("group").size()
    S_w = np.array(info["within_cov"])
    C_b = np.cov(gm.to_numpy().T, ddof=1) - S_w * float(np.mean(1.0 / n_g.to_numpy()))
    w, V = np.linalg.eigh(0.5 * (C_b + C_b.T))
    return (V * np.clip(w, 0, None)) @ V.T


def diag_noise_sd(st: pd.DataFrame, boot: pd.DataFrame) -> dict:
    sig = {f: s11.interpolation_noise(st, f) for f in DIAG}
    floor = {"nLi": float(boot.n_Li_sd_rel.median()), "Cp": float(boot.C_p_sd_rel.median()),
             "Cn": float(boot.C_n_sd_rel.median())}
    for f, s in floor.items():
        sig[f] = max(sig[f], s)
    return sig


def main():
    ensure_dirs()
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    rp = json.loads((RESULTS / "model" / "rom_parameters.json").read_text())
    structure = rp["selection"]["selected"]
    names = s14.STRUCTURES[structure]
    obsj = json.loads((RESULTS / "oxford" / "observation_model.json").read_text())["parameters"]["SPM-R"]
    cells = rv.load_cells()
    sigma = rv.mode_sigma()
    # the empty set (all cells) reproduces the full-data estimates of stages 8, 11, 14 and 17 (check)
    sets = [()] + [(g,) for g in GROUPS] + list(combinations(GROUPS, 2))
    log(f"{len(sets)} exclusion sets; structure {structure}; {N_JOBS} workers")

    # ROM and observation model: single groups from stages 14 and 8, pairs refitted
    roms = {fold_key((g,)): rp[structure][f"logo_G{g}"] for g in GROUPS}
    roms["none"] = dict(params=rp[structure]["all"], resistance=rp[structure]["resistance"])
    pairs = [S for S in sets if len(S) == 2]
    for k, v in Parallel(n_jobs=N_JOBS)(delayed(rom_fold)(S, cells, sigma, names) for S in pairs):
        roms[k] = v
    log(f"ROM folds done ({time.time() - t0:.0f} s)")
    d_all, cv = s08.load_cases()
    d = d_all[d_all.regime == "pre-knee"].reset_index(drop=True)
    P = s08.avg_potentials()
    obs = {fold_key((g,)): obsj[f"logo_G{g}"] for g in GROUPS}
    obs["none"] = obsj["all_groups"]
    for k, v in Parallel(n_jobs=N_JOBS)(delayed(obs_fold)(S, d, cv, P) for S in pairs):
        obs[k] = v
    log(f"observation-model folds done ({time.time() - t0:.0f} s)")

    # multipliers of the training cells under every fold ROM
    mults = dict(Parallel(n_jobs=N_JOBS)(delayed(mult_fold)(S, cells, roms[fold_key(S)], sigma) for S in sets))
    log(f"multiplier folds done ({time.time() - t0:.0f} s)")

    traj = pd.read_parquet(RESULTS / "oxford" / "trajectories.parquet")
    st, _ = s11.build_states()
    boot = pd.read_csv(RESULTS / "oxford" / "dma_bootstrap.csv")
    rows = []
    for S in sets:
        k = fold_key(S)
        M = mults[k]
        C_u, info = s17.heterogeneity_cov(M)
        C_b = between_cov(info, M)
        tr = traj[~traj.group.isin(S)]
        noise = s17.noise_residuals(tr)
        NC = s17.noise_correlation(tr)
        rho_co = {r.output: float(np.clip(r.rho_robust, 0.0, 0.95)) for r in NC[NC.kind == "same group"].itertuples()}
        sig = diag_noise_sd(st[~st.group.isin(S)], boot[~boot.group.isin(S)])
        pd.DataFrame({c: pd.Series(v) for c, v in noise.items()}).to_csv(OUT / f"noise_{k}.csv", index=False)
        out = dict(excluded=[int(g) for g in S], structure=structure, rom=roms[k], obs=obs[k],
                   multipliers=M.to_dict(orient="records"), heterogeneity_cov=C_u.tolist(),
                   heterogeneity_sd=info["heterogeneity_sd"], within_cov=info["within_cov"],
                   group_means=info["group_means"], n_cells_cov=info["n_cells"], n_groups_cov=info["n_groups"],
                   between_group_cov=C_b.tolist(), noise_correlation_cotested=rho_co,
                   noise_mad={c: float(s17._mad(v)) for c, v in noise.items()}, diag_noise_sd=sig)
        (OUT / f"fold_{k}.json").write_text(json.dumps(out, indent=1, default=float))
        rows.append(dict(excluded=k, n_cells_cov=info["n_cells"], n_groups_cov=info["n_groups"],
                         **{f"sd_{c}": float(np.sqrt(C_u[i, i])) for i, c in enumerate(MULT_COLS)},
                         **{f"sdb_{c}": float(np.sqrt(C_b[i, i])) for i, c in enumerate(MULT_COLS)},
                         **{f"rho_{c}": rho_co.get(c, np.nan) for c in ("q", "r", "e")},
                         **{f"mad_{c}": float(s17._mad(v)) for c, v in noise.items()},
                         **{f"sig_{f}": sig[f] for f in DIAG}))
    T = pd.DataFrame(rows)
    T.to_csv(OUT / "folds_summary.csv", index=False)
    pd.set_option("display.width", 250)
    log(T.round(4).to_string())
    log(f"done ({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
