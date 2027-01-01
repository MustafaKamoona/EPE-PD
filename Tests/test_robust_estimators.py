"""Numerical and statistical rules of the robust estimators.

Covers the tie-robust threshold comparisons, the paired (shared-resample) vertex bootstrap, the
log-log Kaplan-Meier interval, the Turnbull bounds, the cell-pair weighting, the worst case over the
common futures and the rule that a missing measurement never counts as equivalence.
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from epepd.stats import kaplan_meier, km_value, turnbull, vertex_bootstrap
from epepd.stats.numerics import n_ties, reaches, strictly_exceeds, tie_tolerance
from epepd.stats.resampling import vertex_bootstrap_multi, vertex_weights
from epepd.stats.survival import km_loglog_ci, turnbull_bounds

PIPELINE = Path(__file__).resolve().parents[1] / "Code" / "pipeline"


def load_stage(name: str):
    """Import a pipeline stage as a module (the stages guard their entry points)."""
    spec = importlib.util.spec_from_file_location(name, PIPELINE / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


# ------------------------------------------------------------------ tie-robust thresholds

def test_values_equal_to_the_threshold_up_to_rounding_are_ties():
    thr = 2.0234722784296664
    x = np.array([thr, thr + 3e-14, thr - 3e-14, thr * (1 + 1e-6), thr * (1 - 1e-6)])
    assert strictly_exceeds(x, thr).tolist() == [False, False, False, True, False]
    assert reaches(x, thr).tolist() == [True, True, True, True, False]
    assert n_ties(x, thr) == 3
    # a plain comparison misclassifies the rounding-level difference
    assert (x > thr).tolist()[1] is True


def test_tie_tolerance_has_an_absolute_floor():
    assert tie_tolerance(0.0) == pytest.approx(1e-12)
    assert tie_tolerance(1e6) == pytest.approx(1e-3)


# ------------------------------------------------------------------ paired vertex bootstrap

def _pairs(n_cells=8):
    cells = [f"c{i}" for i in range(n_cells)]
    rows = [dict(cell_a=a, cell_b=b, x=float(i + j), y=float((i * j) % 3))
            for i, a in enumerate(cells) for j, b in enumerate(cells) if i < j]
    return pd.DataFrame(rows)


def test_vertex_weights_product_of_multiplicities_and_no_self_pairs():
    P = _pairs(5)
    w = next(vertex_weights(P, 1, np.random.default_rng(3)))
    gen = np.random.default_rng(3)
    units = np.unique(np.r_[P.cell_a, P.cell_b])
    draw = gen.integers(0, len(units), len(units))
    m = dict(zip(units, np.bincount(draw, minlength=len(units))))
    expected = np.array([m[a] * m[b] for a, b in zip(P.cell_a, P.cell_b)], float)
    np.testing.assert_allclose(w, expected)
    assert np.all(w >= 0)


def test_multi_bootstrap_shares_resamples_between_components():
    P = _pairs()
    stat_x = lambda d, w: float(np.sum(w * d.x) / w.sum())        # noqa: E731
    stat_y = lambda d, w: float(np.sum(w * d.y) / w.sum())        # noqa: E731
    B = vertex_bootstrap_multi(P, lambda d, w: np.r_[stat_x(d, w), stat_y(d, w)], 200, np.random.default_rng(11))
    bx = vertex_bootstrap(P, stat_x, 200, np.random.default_rng(11))
    by = vertex_bootstrap(P, stat_y, 200, np.random.default_rng(11))
    assert B.shape == (200, 2)
    np.testing.assert_allclose(B[:, 0], bx)
    np.testing.assert_allclose(B[:, 1], by)
    # the paired difference uses the same resample for both components
    bd = vertex_bootstrap(P, lambda d, w: stat_x(d, w) - stat_y(d, w), 200, np.random.default_rng(11))
    np.testing.assert_allclose(B[:, 0] - B[:, 1], bd)


# ------------------------------------------------------------------ survival intervals and bounds

def test_km_loglog_interval_matches_greenwood_formula():
    from statsmodels.duration.survfunc import SurvfuncRight

    rng = np.random.default_rng(5)
    t = np.round(rng.exponential(60, 40), 1)
    c = rng.uniform(20, 120, 40)
    time, event = np.minimum(t, c), t <= c
    km = kaplan_meier(time, event)
    S = km_value(km, 70.0)
    lo, hi = km_loglog_ci(km, 70.0)
    sf = SurvfuncRight(time, event.astype(int))
    k = np.searchsorted(sf.surv_times, 70.0, side="right") - 1
    se = float(sf.surv_prob_se[k])                         # Greenwood standard error of S
    half = 1.959963984540054 * se / (S * abs(np.log(S)))
    assert S == pytest.approx(float(sf.surv_prob[k]), abs=1e-12)
    assert lo == pytest.approx(S ** np.exp(half), rel=1e-9)
    assert hi == pytest.approx(S ** np.exp(-half), rel=1e-9)
    assert 0.0 < lo < S < hi < 1.0


def test_km_loglog_interval_undefined_at_zero_or_one():
    km = kaplan_meier(np.array([5.0, 6.0, 7.0]), np.array([True, True, True]))
    assert all(np.isnan(km_loglog_ci(km, 2.0)))           # S = 1
    assert all(np.isnan(km_loglog_ci(km, 8.0)))           # S = 0


def test_turnbull_bounds_bracket_the_survival_function():
    L = np.array([0.0, 10.0, 20.0, 5.0, 30.0, 40.0])
    R = np.array([10.0, 30.0, 25.0, np.inf, np.inf, 50.0])
    tb = turnbull(L, R)
    for t in (5.0, 12.0, 22.0, 26.0, 45.0, 60.0):
        lo, hi = turnbull_bounds(tb, t)
        assert lo <= hi + 1e-12
        assert 0.0 <= lo and hi <= 1.0
    # identified where no interval with mass straddles t
    assert turnbull_bounds(tb, 60.0)[0] == pytest.approx(turnbull_bounds(tb, 60.0)[1])


def test_turnbull_bounds_simple_masses():
    tb = pd.DataFrame(dict(q=[0.0, 10.0], p=[5.0, 20.0], mass=[0.25, 0.75]))
    assert turnbull_bounds(tb, 4.0) == pytest.approx((0.75, 1.0))     # first interval straddles t
    assert turnbull_bounds(tb, 5.0) == pytest.approx((0.75, 0.75))
    assert turnbull_bounds(tb, 15.0) == pytest.approx((0.0, 0.75))
    assert turnbull_bounds(tb, 20.0) == pytest.approx((0.0, 0.0))


# ------------------------------------------------------------------ weighting and aggregation

def test_cell_pair_weights_give_equal_total_weight_per_physical_pair():
    s11 = load_stage("s11_oxford_state_ambiguity")
    M = pd.DataFrame(dict(cell_a=["A", "B", "A", "C", "C"], cell_b=["B", "A", "C", "A", "D"]))
    w = s11.cell_pair_weights(M)
    np.testing.assert_allclose(w, [0.5, 0.5, 0.5, 0.5, 1.0])     # (A, B) and (B, A) are one physical pair
    key = [" | ".join(sorted(p)) for p in zip(M.cell_a, M.cell_b)]
    assert pd.Series(w).groupby(key).sum().tolist() == [1.0, 1.0, 1.0]


def _cf_records():
    rows = []
    for (i, j, a, b, des), dinc, dabs in (
            ((0, 1, "A", "B", "cross"), (0.4, 0.4, 0.4), (0.5, 0.9, 1.4)),
            ((2, 3, "A", "B", "cross"), (1.3, 1.3, 1.3), (0.2, 0.3, 0.4)),
            ((4, 5, "C", "D", "same group"), (0.2, 0.2, 0.2), (np.nan, 0.5, 0.6))):
        for f in (0, 1, 2):
            r = dict(i=i, j=j, cell_a=a, cell_b=b, group_a=1, group_b=2, design=des, dq0=0.0, dr0=0.0, de0=0.0,
                     future=f, valid_until=300.0, D0=0.1 if f else np.nan)
            for H in (50, 100, 200, 300):
                r[f"Dinc_H{H}"] = dinc[f]
                r[f"D_H{H}"] = dabs[f] if f else np.nan
            rows.append(r)
    return pd.DataFrame(rows)


def test_worst_case_over_futures_per_origin_pair():
    s16 = load_stage("s16_counterfactual_divergence")
    T = s16.origin_pair_table(_cf_records(), 0.0025).set_index(["i", "j"])
    assert T.loc[(0, 1), "D_H200"] == pytest.approx(1.4)            # absolute: maximum over futures 1, 2
    assert T.loc[(4, 5), "D_H200"] == pytest.approx(0.6)            # maximum over the single futures
    assert T.loc[(2, 3), "Dinc_H200"] == pytest.approx(1.3)         # incremental: robust record (future 0)
    assert T.n_futures.tolist() == [2, 2, 2]


def test_equivalence_shares_cell_pair_weighting_and_missing_values():
    s16 = load_stage("s16_counterfactual_divergence")
    T = s16.origin_pair_table(_cf_records(), 0.0025)
    T.loc[T.i == 4, "Dinc_H200"] = np.nan                            # a missing divergence
    names, stat = s16.equivalence_stats(T)
    est = dict(zip([f"{n}|origin" for n in names] + [f"{n}|cell" for n in names], stat(T, np.ones(len(T)))))
    # origin pairs (0,1) equivalent, (2,3) not, (4,5) missing -> excluded, never counted as equivalent
    assert est["inc_equiv_H200|origin"] == pytest.approx(0.5)
    assert est["inc_equiv_H200|cell"] == pytest.approx(0.5)           # both remaining records share cell pair A|B
    # absolute: (0,1) violated (1.4), (2,3) equivalent, (4,5) equivalent; cell pairs A|B (1/2 each), C|D (1)
    assert est["abs_equiv_H200|origin"] == pytest.approx(2 / 3)
    assert est["abs_equiv_H200|cell"] == pytest.approx((0.5 + 1.0) / 2.0)


def test_attribution_record_weights():
    s16b = load_stage("s16b_attribution_sensitivity")
    d = pd.DataFrame(dict(cell_pair=["A | B"] * 6 + ["C | D"] * 2))
    np.testing.assert_allclose(s16b.record_weights(d, "origin pair"), np.ones(8))
    w = s16b.record_weights(d, "cell pair")
    assert w[:6].sum() == pytest.approx(1.0) and w[6:].sum() == pytest.approx(1.0)


def test_state_shares_treat_only_measured_exceedances_as_non_equivalent():
    s11 = load_stage("s11_oxford_state_ambiguity")
    M = pd.DataFrame(dict(Dz_L2=[0.5, 2.0, np.nan], Dz_L3=[1.5, 2.0, 0.3]))
    sh = s11.pair_shares(M.iloc[:2], ["Dz_L2", "Dz_L3"], np.ones(2), np.ones(2))
    np.testing.assert_allclose(sh, [0.5, 1.0])
    # the primary analysis is complete case: an observation with a missing feature is excluded upstream
    complete = M.notna().all(axis=1)
    assert complete.tolist() == [True, True, False]
