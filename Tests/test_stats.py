"""Statistical verification: survival estimators, resampling and metrics.

Independent checks compare the project implementations with scikit-learn and statsmodels.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from epepd.stats import (average_precision, balanced_accuracy, brier, kaplan_meier, km_median, km_rmst, km_value,
                         order_statistic_band, roc_auc, turnbull, vertex_bootstrap, weighted_mean)

RNG = np.random.default_rng(7)


def test_km_without_censoring_is_empirical_survival():
    t = RNG.exponential(10, 200)
    km = kaplan_meier(t, np.ones(200, bool))
    for q in (2.0, 5.0, 10.0, 20.0):
        assert km_value(km, q) == pytest.approx(np.mean(t > q), abs=1e-12)


def test_km_against_statsmodels():
    from statsmodels.duration.survfunc import SurvfuncRight

    t = np.round(RNG.exponential(10, 150), 1)
    c = RNG.exponential(15, 150)
    time = np.minimum(t, c)
    event = t <= c
    km = kaplan_meier(time, event)
    sf = SurvfuncRight(time, event.astype(int))
    for tt, ss in zip(sf.surv_times, sf.surv_prob):
        assert km_value(km, tt) == pytest.approx(ss, abs=1e-10)
    # Greenwood standard errors (undefined once the survival estimate reaches zero)
    for tt, se in zip(sf.surv_times, sf.surv_prob_se):
        if not np.isfinite(se):
            continue
        row = km[km.t == tt]
        assert float(row.se.iloc[0]) == pytest.approx(se, rel=1e-8, abs=1e-12)


def test_km_median_not_reached_and_rmst():
    km = kaplan_meier([1, 2, 3, 4], [True, False, False, False])
    assert np.isinf(km_median(km))
    assert km_rmst(km, 4.0) == pytest.approx(1.0 + 3 * 0.75)


def test_km_initial_violations_at_zero():
    km = kaplan_meier([0, 0, 5, 7], [True, True, True, False])
    assert km_value(km, 0.0) == pytest.approx(0.5)
    assert km_value(km, 5.0) == pytest.approx(0.25)


def test_turnbull_reduces_to_km_for_exact_and_right_censored():
    t = np.array([1.0, 2.0, 2.0, 3.0, 5.0, 6.0])
    ev = np.array([True, True, False, True, False, True])
    L = t.copy()
    R = np.where(ev, t, np.inf)
    tb = turnbull(L, R)
    km = kaplan_meier(t, ev)
    for _, row in tb.iterrows():
        if np.isfinite(row.p):
            assert row.S == pytest.approx(km_value(km, row.p), abs=1e-6)


def test_turnbull_interval_masses_sum_to_one():
    L = np.array([0.0, 1.0, 2.0, 0.0, 3.0, 4.0])
    R = np.array([2.0, 3.0, 4.0, 1.0, np.inf, np.inf])
    tb = turnbull(L, R)
    assert tb.mass.sum() == pytest.approx(1.0, abs=1e-9)
    assert np.all(tb.mass >= -1e-12)


def test_turnbull_degenerate_point_excluded_from_open_left_end():
    tb = turnbull(np.array([0.0, 0.0]), np.array([0.0, 2.0]))
    assert tb.mass.sum() == pytest.approx(1.0)
    point = tb[(tb.q == 0) & (tb.p == 0)]
    assert float(point.mass.iloc[0]) == pytest.approx(0.5, abs=1e-6)


def test_auc_ap_against_sklearn():
    from sklearn.metrics import average_precision_score, roc_auc_score

    y = RNG.uniform(size=300) < 0.3
    s = np.round(y * 0.8 + RNG.normal(size=300), 1)  # rounding creates ties
    assert roc_auc(y, s) == pytest.approx(roc_auc_score(y, s), abs=1e-12)
    assert average_precision(y, s) == pytest.approx(average_precision_score(y, s), abs=1e-12)


def test_weighted_metrics_equal_replication():
    y = RNG.uniform(size=50) < 0.4
    s = RNG.normal(size=50) + y
    w = RNG.integers(1, 4, 50).astype(float)
    rep = np.repeat(np.arange(50), w.astype(int))
    assert roc_auc(y, s, w) == pytest.approx(roc_auc(y[rep], s[rep]), abs=1e-12)
    assert average_precision(y, s, w) == pytest.approx(average_precision(y[rep], s[rep]), abs=1e-12)
    assert balanced_accuracy(y, s > 0.5, w) == pytest.approx(balanced_accuracy(y[rep], s[rep] > 0.5))
    assert brier(y, 1 / (1 + np.exp(-s)), w) == pytest.approx(brier(y[rep], 1 / (1 + np.exp(-s[rep]))))


def test_vertex_bootstrap_weights():
    cells = [f"c{k}" for k in range(6)]
    pairs = pd.DataFrame([(a, b, float(i + j)) for i, a in enumerate(cells) for j, b in enumerate(cells) if i < j],
                         columns=["cell_a", "cell_b", "x"])
    full = weighted_mean(pairs.x.to_numpy(), np.ones(len(pairs)))
    boot = vertex_bootstrap(pairs, lambda d, w: weighted_mean(d.x.to_numpy(), w), 400, np.random.default_rng(1))
    assert np.isfinite(boot).mean() > 0.95
    assert abs(np.nanmean(boot) - full) < 0.5


@pytest.mark.parametrize("n,k", [(19, 1), (20, 1), (38, 1), (39, 2), (99, 5)])
def test_order_statistic_band_nominal_level(n, k):
    x = np.arange(n, dtype=float)[::-1]
    lo, hi, nominal = order_statistic_band(x, level=0.90)
    assert lo == k - 1 and hi == n - k
    assert nominal == pytest.approx((n + 1 - 2 * k) / (n + 1)) and nominal >= 0.90


def test_order_statistic_band_exact_coverage_and_minimum_size():
    # a new exchangeable draw falls inside with the stated probability (19 samples: 0.90)
    rng = np.random.default_rng(11)
    S = rng.lognormal(size=(19, 40_000))                       # 40 000 independent replications, skewed
    new = rng.lognormal(size=40_000)
    lo, hi, nominal = order_statistic_band(S, level=0.90)
    cover = np.mean((new >= lo) & (new <= hi))
    assert nominal == pytest.approx(0.90)
    assert abs(cover - nominal) < 4 * np.sqrt(0.9 * 0.1 / 40_000)
    # interpolated quantiles of a small set under-cover (the artifact the band avoids)
    q_lo, q_hi = np.quantile(S[:5], 0.05, axis=0), np.quantile(S[:5], 0.95, axis=0)
    assert np.mean((new >= q_lo) & (new <= q_hi)) < 0.65
    with pytest.raises(ValueError):
        order_statistic_band(S[:18], level=0.90)

