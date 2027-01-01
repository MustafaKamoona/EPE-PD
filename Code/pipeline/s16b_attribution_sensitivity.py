"""Stage 16b - Oxford: sensitivity of the observable/latent attribution of counterfactual divergence.

Evidence type: model-based counterfactual (interpretation of the model, not an experimental result).

The attribution of stage 16 swaps the whole latent kinetic state K (the model state reconstructed from
the measured history: consumed lithium, passivation state, active-material losses, exposures) between
the two cells of a matched pair, keeping the observable electrode state O (degradation modes,
resistance profile, measured performance). This stage checks how much of the latent share depends on
the construction and on the model:

* interaction: the two-factor Shapley values split the interaction f_OK - f_O - f_K equally; its size
  relative to f_OK is reported;
* composition: the latent share of different-protocol pairs with and without a storage (G6) cell;
* partial swaps (one at a time, symmetrised over the base cell): only the passivation state ell, and
  the kinetic state without ell, of the other cell;
* model structure: the full decomposition repeated with the memoryless SEI structure (no renewal,
  ell = ell_0 + L, so the passivation state carries no history beyond the consumed lithium) and with
  the exposure resistance law.

The pairs, futures, horizon (200 d) and divergence are those of stage 16 (delta = 0.25 pp).

Aggregation. A share is a ratio of sums over records (origin pair x future), for example the
latent share sum(w phi_K) / sum(w D). Cell-pair weighting (primary) gives every physical cell pair
the same total weight, divided equally among its records (its matched origin pairs and, within each,
the nine futures); origin-pair weighting gives every record the same weight (sensitivity). 95 %
intervals: vertex bootstrap over cells (N_BOOT resamples, both weightings on the same resamples).
The attribution is a property of the model and of the two-factor construction, not an experimental
identification of mechanisms.

Influence analysis (cf_leave_one_cell_out.csv): the main counterfactual shares recomputed with each
cell removed in turn, from the saved records.

Outputs (Results/counterfactual): cf_attribution_sensitivity.csv, cf_attribution_sensitivity_pairs.parquet,
         cf_leave_one_cell_out.csv
``--summaries-only`` recomputes the summaries from the saved records without simulation.
"""
from __future__ import annotations

import json
import os
import sys
import time
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from joblib import Parallel, delayed  # noqa: E402

import s16_counterfactual_divergence as s16  # noqa: E402
from epepd.config import DATA_METADATA, DATA_PROCESSED, RESULTS, ensure_dirs, rng  # noqa: E402
from epepd.stats import percentile_ci, vertex_bootstrap_multi  # noqa: E402
from epepd.electrochem import counterfactual as cf  # noqa: E402
from epepd.electrochem import degradation as dg  # noqa: E402
from epepd.electrochem import rom_validation as rv  # noqa: E402

OUT = RESULTS / "counterfactual"
H = s16.H_MAIN
STORAGE_GROUP = 6
N_BOOT = 2000
SMOKE = os.environ.get("EPEPD_SMOKE") == "1"      # a few pairs only, no files written


def with_state(o: cf.Origin, **fields) -> cf.Origin:
    """Origin ``o`` with some fields of its latent model state replaced."""
    s = o.K.state.copy()
    for k, v in fields.items():
        setattr(s, k, v)
    return replace(o, K=replace(o.K, state=s))


def job(pairs, origins, p, rho, law, rates, obs, V_full, refs, partial: bool) -> list:
    P = rv.avg_potentials()
    t = np.arange(0.0, H + 1e-9, s16.STEP)
    out = []

    def Y(o, k):
        return cf.future_performance(o, p, cf.common_schedule(k, rates, H, s16.STEP), rho, P, obs, V_full, refs, law=law)

    def D(A, B):
        return cf.divergence_metrics(A, B, t, s16.W, (H,), ()).get(f"Dinc_H{int(H)}", np.nan)

    for i, j in pairs:
        a, b = origins[i], origins[j]
        M1, M2 = cf.mixed(b, a), cf.mixed(a, b)            # (O_b, K_a), (O_a, K_b)
        if partial:
            a_ell, b_ell = with_state(a, ell=b.K.state.ell), with_state(b, ell=a.K.state.ell)
            a_rest = replace(a, K=replace(b.K, state=with_state(b, ell=a.K.state.ell).K.state))   # K_b except ell_a
            b_rest = replace(b, K=replace(a.K, state=with_state(a, ell=b.K.state.ell).K.state))
        for k in s16.FUTURES:
            Ya, Yb, Y1, Y2 = Y(a, k), Y(b, k), Y(M1, k), Y(M2, k)
            f_ab = D(Ya, Yb)
            fO_a, fK_a = D(Ya, Y1), D(Ya, Y2)
            fO_b, fK_b = D(Yb, Y2), D(Yb, Y1)
            phiO_a, phiK_a = cf.shapley_two_factor(fO_a, fK_a, f_ab)
            phiO_b, phiK_b = cf.shapley_two_factor(fO_b, fK_b, f_ab)
            r = dict(i=i, j=j, future=k, D=f_ab, phi_O=0.5 * (phiO_a + phiO_b), phi_K=0.5 * (phiK_a + phiK_b),
                     interaction=f_ab - 0.5 * (fO_a + fK_a + fO_b + fK_b))
            if partial:
                r["f_ell"] = 0.5 * (D(Ya, Y(a_ell, k)) + D(Yb, Y(b_ell, k)))
                r["f_K_without_ell"] = 0.5 * (D(Ya, Y(a_rest, k)) + D(Yb, Y(b_rest, k)))
            out.append(r)
    return out


def subsets(Dd: pd.DataFrame) -> list:
    g6 = (Dd.group_a == STORAGE_GROUP) | (Dd.group_b == STORAGE_GROUP)
    return [("same group", Dd.design == "same group"), ("period", Dd.design == "period"), ("cross", Dd.design == "cross"),
            ("cross, with a G6 cell", (Dd.design == "cross") & g6), ("cross, without G6", (Dd.design == "cross") & ~g6),
            ("all", pd.Series(True, index=Dd.index))]


def record_weights(d: pd.DataFrame, weighting: str) -> np.ndarray:
    """Equal weight per record, or equal total weight per physical cell pair."""
    if weighting == "origin pair":
        return np.ones(len(d))
    return 1.0 / d.cell_pair.map(d.cell_pair.value_counts()).to_numpy(float)


def share_stats(d: pd.DataFrame) -> tuple[list, callable]:
    """Ratios of weighted sums for both weightings (vectorised for the bootstrap)."""
    w0 = {k: record_weights(d, k) for k in ("origin pair", "cell pair")}
    D, K, O, I = (d[c].to_numpy(float) for c in ("D", "phi_K", "phi_O", "interaction"))
    worst = np.zeros(len(d), bool)
    worst[d.reset_index(drop=True).groupby(["i", "j"]).D.idxmax().to_numpy()] = True
    wp = 1.0 / d.cell_pair.map(d[worst].cell_pair.value_counts()).to_numpy(float)     # per worst record
    names = ["share_K", "share_O", "interaction_share", "share_K_worst_future"]
    has_ell = "f_ell" in d and d.f_ell.notna().any()
    if has_ell:
        E, R = d.f_ell.to_numpy(float), d.f_K_without_ell.to_numpy(float)
        names += ["ell_only_over_D", "K_without_ell_over_D"]

    def stat(_, wb):
        out = []
        for k in ("origin pair", "cell pair"):
            w = w0[k] * wb
            s = np.sum(w * D)
            ww = (np.ones(len(d)) if k == "origin pair" else wp) * wb * worst
            v = [np.sum(w * K) / s, np.sum(w * O) / s, np.sum(w * np.abs(I)) / s, np.sum(ww * K) / np.sum(ww * D)]
            if has_ell:
                v += [np.sum(w * E) / s, np.sum(w * R) / s]
            out += v
        return np.array(out)
    return names, stat


def summarise(Dd: pd.DataFrame, gen=None) -> pd.DataFrame:
    """Attribution shares by model variant and subset, for both weightings, with vertex-bootstrap
    intervals when ``gen`` is given."""
    rows = []
    for var, g in Dd.groupby("variant", sort=False):
        for name, m in subsets(g):
            d = g[m.to_numpy(bool)].dropna(subset=["D"]).reset_index(drop=True)
            if not len(d):
                continue
            names, stat = share_stats(d)
            est = stat(d, np.ones(len(d)))
            B = vertex_bootstrap_multi(d, stat, N_BOOT, gen) if gen is not None else None
            k = len(names)
            for wi, wname in enumerate(("cell pair", "origin pair")):
                off = k if wname == "cell pair" else 0
                r = dict(variant=var, subset=name, weighting=wname, n_records=len(d),
                         n_pairs=int(d[["i", "j"]].drop_duplicates().shape[0]), n_cell_pairs=int(d.cell_pair.nunique()),
                         median_D=float(d.D.median()))
                for n, nm in enumerate(names):
                    r[nm] = float(est[off + n])
                    if B is not None:
                        r[f"{nm}_ci_lo"], r[f"{nm}_ci_hi"] = percentile_ci(B[:, off + n])
                r["n_boot"] = N_BOOT if B is not None else 0
                rows.append(r)
    return pd.DataFrame(rows)


def leave_one_cell_out(Dd: pd.DataFrame, cfp: pd.DataFrame) -> pd.DataFrame:
    """Main counterfactual shares with each cell removed in turn (selected model; delta = 0.25 pp)."""
    sel = Dd[Dd.variant.str.startswith("selected")]
    rob = cfp[(cfp.future == 0) & (cfp.dq0.abs() <= s16.DELTAS[0] + 1e-12)].copy()
    rob["cell_pair"] = [s16.cell_pair(a, b) for a, b in zip(rob.cell_a, rob.cell_b)]

    def shares(excl):
        out = {}
        R = rob[(rob.cell_a != excl) & (rob.cell_b != excl)]
        for name, m in (("all", np.ones(len(R), bool)), ("cross", (R.design == "cross").to_numpy())):
            x = R[m]
            v = x.Dinc_H200.to_numpy(float) > 1
            wc = 1.0 / x.cell_pair.map(x.cell_pair.value_counts()).to_numpy(float)
            out[f"frac_Dinc_rob_H200_gt1_{name}_origin_pair"] = float(v.mean())
            out[f"frac_Dinc_rob_H200_gt1_{name}_cell_pair"] = float(np.sum(wc * v) / wc.sum())
        S = sel[(sel.cell_a != excl) & (sel.cell_b != excl) & (sel.design == "cross")]
        for wname in ("origin pair", "cell pair"):
            w = record_weights(S, wname)
            out[f"latent_share_cross_{wname.replace(' ', '_')}"] = float(np.sum(w * S.phi_K) / np.sum(w * S.D))
        return out
    base = shares(None)
    rows = [dict(excluded_cell="none", n_origin_pairs=len(rob), **base)]
    for c in sorted(set(rob.cell_a) | set(rob.cell_b)):
        n = int(((rob.cell_a == c) | (rob.cell_b == c)).sum())
        rows.append(dict(excluded_cell=c, n_origin_pairs_removed=n, **shares(c)))
    L = pd.DataFrame(rows)
    for k in base:
        L[f"change_{k}"] = L[k] - base[k]
    return L


def write_summaries(Dd: pd.DataFrame) -> pd.DataFrame:
    org = pd.read_csv(OUT / "origins.csv")
    Dd = Dd.copy()
    Dd["cell_a"], Dd["cell_b"] = org.cell_id.to_numpy()[Dd.i], org.cell_id.to_numpy()[Dd.j]
    Dd["cell_pair"] = [s16.cell_pair(a, b) for a, b in zip(Dd.cell_a, Dd.cell_b)]
    S = summarise(Dd, rng("cf_attribution_vertex_bootstrap"))
    S.to_csv(OUT / "cf_attribution_sensitivity.csv", index=False)
    L = leave_one_cell_out(Dd, pd.read_parquet(OUT / "cf_pairs.parquet"))
    L.to_csv(OUT / "cf_leave_one_cell_out.csv", index=False)
    return S


def summaries_only():
    Dd = pd.read_parquet(OUT / "cf_attribution_sensitivity_pairs.parquet")
    S = write_summaries(Dd)
    pd.set_option("display.width", 250)
    print(S[["variant", "subset", "weighting", "n_pairs", "n_cell_pairs", "share_K", "share_K_ci_lo", "share_K_ci_hi",
             "interaction_share", "share_K_worst_future"]].round(3).to_string(), flush=True)


def main():
    ensure_dirs()
    t0 = time.time()
    refs = json.loads((DATA_METADATA / "oxford_reference_values.json").read_text())
    rp = json.loads((RESULTS / "model" / "rom_parameters.json").read_text())
    structure = rp["selection"]["selected"]
    obsj = rv.load_obs_params()
    obs, V_full = obsj["params"]["all_groups"], obsj["V_full"]
    rpt = pd.read_parquet(DATA_PROCESSED / "oxford_rpt.parquet")
    dmaf = pd.read_parquet(DATA_PROCESSED / "oxford_dma.parquet")
    rates = pd.read_csv(OUT / "protocol_rates.csv")
    org = pd.read_csv(OUT / "origins.csv")
    dec = pd.read_csv(OUT / "cf_decomposition.csv")
    meta = dec.drop_duplicates(["i", "j"])[["i", "j", "design", "group_a", "group_b"]]
    pairs = meta[["i", "j"]].to_numpy().tolist()
    if SMOKE:
        pairs = pairs[::200]
    variants = [("selected (SEI with renewal)", structure, "state", True),
                ("SEI without renewal", "SEI", "state", False),
                ("exposure resistance law", structure, "exposure", False)]
    rows = []
    for label, struct, law, partial in variants:
        p = dg.Params(**rp[struct]["all"])
        rho = np.array(rp[struct]["resistance"][law])
        origins = cf.origins_from_cells(rv.load_cells(), p, rpt, dmaf, refs)
        assert [(o.cell_id, o.rpt_index) for o in origins] == list(zip(org.cell_id, org.rpt_index))
        t1 = time.time()
        res = Parallel(n_jobs=2 if SMOKE else s16.N_JOBS)(delayed(job)(ch, origins, p, rho, law, rates, obs, V_full, refs, partial)
                                          for ch in s16.chunks(pairs, 4 * s16.N_JOBS))
        R = pd.DataFrame([r for part in res for r in part]).assign(variant=label)
        rows.append(R)
        print(f"{label}: {len(R)} records in {time.time() - t1:.0f} s", flush=True)
    Dd = pd.concat(rows, ignore_index=True).merge(meta, on=["i", "j"], how="left")
    ref = Dd[Dd.variant == variants[0][0]].merge(dec[["i", "j", "future", "D", "phi_K"]], on=["i", "j", "future"],
                                                 suffixes=("", "_s16"))
    dev = float(np.nanmax(np.abs(ref.D - ref.D_s16)))
    print(f"max |D - D(stage 16)| for the selected model: {dev:.2e}", flush=True)
    if SMOKE:
        S = summarise(Dd.assign(cell_pair=Dd.i.astype(str) + " | " + Dd.j.astype(str)))
    else:
        Dd.to_parquet(OUT / "cf_attribution_sensitivity_pairs.parquet", index=False)
        S = write_summaries(Dd)
    pd.set_option("display.width", 250)
    print(S.round(3).to_string(), flush=True)
    print(f"total {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    summaries_only() if "--summaries-only" in sys.argv else main()
