"""Mathematical verification of the EPE-PD framework implementation.

Every test checks a property that follows from the definitions of the framework (README, "The EPE-PD framework"; metric
properties, exactness of maxima for piecewise-affine trajectories, censoring logic, monotonicity in
tolerance and horizon, nestedness of feasible sets) or compares an implementation against a
closed-form result.
"""
from __future__ import annotations

import numpy as np
import pytest

from epepd.framework import (align_pair, certify_pair, chebyshev_radius_inf, divergence, equivalence_horizon,
                             equivalence_horizons, incremental_divergence, max_divergence, nested_masks,
                             prognostic_diameter, relative_ambiguity_reduction, robust_divergence, robust_horizon,
                             time_averaged_divergence, weighted_norm)
from epepd.framework.ambiguity import diameter_profile, pairwise_divergence_quantile

RNG = np.random.default_rng(12345)
W3 = np.array([1 / 0.01, 1 / 0.05, 1 / 0.01])


def random_traj(n=12, m=3, scale=0.02, T=100.0):
    t = np.r_[0.0, np.sort(RNG.uniform(0, T, n - 2)), T]
    Y = 1.0 + np.cumsum(RNG.normal(0, scale, (n, m)), axis=0)
    return t, Y


# ---------------------------------------------------------------- norms and divergence ------
@pytest.mark.parametrize("p", [1.0, 2.0, 3.0, np.inf])
def test_weighted_norm_properties(p):
    x = RNG.normal(size=(50, 3))
    y = RNG.normal(size=(50, 3))
    nx, ny, nxy = weighted_norm(x, W3, p), weighted_norm(y, W3, p), weighted_norm(x + y, W3, p)
    assert np.all(nx >= 0)
    assert np.all(nxy <= nx + ny + 1e-9)                      # triangle inequality
    assert np.allclose(weighted_norm(-2.5 * x, W3, p), 2.5 * nx)   # absolute homogeneity
    assert np.allclose(weighted_norm(np.zeros((4, 3)), W3, p), 0.0)


def test_weighted_norm_closed_form():
    d = np.array([[0.003, -0.02, 0.004]])
    assert np.isclose(weighted_norm(d, W3, np.inf)[0], max(0.3, 0.4, 0.4))
    assert np.isclose(weighted_norm(d, W3, 2.0)[0], np.sqrt(0.09 + 0.16 + 0.16))


def test_divergence_symmetry_and_identity():
    t, Ya = random_traj()
    _, Yb = random_traj()
    for p in (2.0, np.inf):
        assert np.allclose(divergence(Ya, Yb, W3, p), divergence(Yb, Ya, W3, p))
        assert np.allclose(divergence(Ya, Ya, W3, p), 0.0)


def test_incremental_divergence_bounds():
    t, Ya = random_traj()
    _, Yb = random_traj()
    for p in (2.0, np.inf):
        D = divergence(Ya, Yb, W3, p)
        Dinc = incremental_divergence(Ya, Yb, W3, p)
        assert Dinc[0] == pytest.approx(0.0)
        assert np.all(D <= D[0] + Dinc + 1e-9)
        assert np.all(Dinc <= D + D[0] + 1e-9)
        # a common offset does not change the incremental divergence
        assert np.allclose(incremental_divergence(Ya + 0.05, Yb, W3, p), Dinc)


def test_approximate_transitivity():
    t, Ya = random_traj()
    _, Yb = random_traj()
    _, Yc = random_traj()
    for p in (2.0, np.inf):
        Dab = divergence(Ya, Yb, W3, p)
        Dbc = divergence(Yb, Yc, W3, p)
        Dac = divergence(Ya, Yc, W3, p)
        assert np.all(Dac <= Dab + Dbc + 1e-9)
        e1, e2 = Dab.max(), Dbc.max()
        assert Dac.max() <= e1 + e2 + 1e-9


# ---------------------------------------------------------------- exact maximum and average -
@pytest.mark.parametrize("p", [2.0, np.inf])
def test_max_divergence_exact_vs_fine_sampling(p):
    for _ in range(20):
        t, Ya = random_traj()
        _, Yb = random_traj(scale=0.03)
        dY = Ya - Yb
        H = RNG.uniform(10, 100)
        exact = max_divergence(t, dY, W3, p, H)
        tf = np.linspace(0, H, 20001)
        dYf = np.column_stack([np.interp(tf, t, dY[:, k]) for k in range(3)])
        fine = weighted_norm(dYf, W3, p).max()
        assert fine <= exact + 1e-9
        assert exact - fine < 1e-6 * max(1.0, exact) + 1e-3 * exact


def test_time_average_closed_form_1d():
    # d(tau) = a + b tau with a sign change; integral of |d| has a closed form
    a, b, H = -0.5, 1.0, 2.0
    t = np.array([0.0, H])
    dY = np.array([[a], [a + b * H]])
    exact = (0.5 * a * a / b + 0.5 * (a + b * H) ** 2 / b) / H
    for p in (2.0, np.inf, 1.0):
        assert time_averaged_divergence(t, dY, [1.0], p, n_sub=64) == pytest.approx(exact, rel=1e-6)


def test_time_average_closed_form_2d():
    # |a + b s| with a orthogonal to b: integral of sqrt(A^2 + B^2 s^2) over [0, 1]
    A, B = 0.3, 1.7
    t = np.array([0.0, 1.0])
    dY = np.array([[A, 0.0], [A, B]])
    F = lambda s: 0.5 * (s * np.sqrt(A * A + B * B * s * s) + A * A / B * np.arcsinh(B * s / A))
    assert time_averaged_divergence(t, dY, [1.0, 1.0], 2.0) == pytest.approx(F(1.0) - F(0.0), rel=1e-9)


def test_time_average_bounded_by_max():
    t, Ya = random_traj()
    _, Yb = random_traj()
    dY = Ya - Yb
    for p in (2.0, np.inf):
        assert time_averaged_divergence(t, dY, W3, p) <= max_divergence(t, dY, W3, p) + 1e-12


# ---------------------------------------------------------------- equivalence horizon -------
def test_horizon_exact_linear_crossing():
    t = np.linspace(0, 1, 6)
    dY = t[:, None] * np.array([[1.0, 0.0, 0.0]])
    r = equivalence_horizon(t, dY, [1, 1, 1], eps=0.35, p=np.inf)
    assert r.event and not r.censored and not r.initial_violation
    assert r.T == pytest.approx(0.35, abs=1e-10)
    assert r.T_lower == pytest.approx(0.2) and r.T_upper == pytest.approx(0.4)
    assert r.T_lower <= r.T <= r.T_upper


def test_horizon_nonlinear_norm_crossing():
    # two components growing linearly: inf-norm and 2-norm crossings in closed form
    t = np.array([0.0, 10.0])
    dY = np.array([[0.0, 0.0], [3.0, 4.0]])
    r2 = equivalence_horizon(t, dY, [1, 1], eps=2.5, p=2.0)
    rinf = equivalence_horizon(t, dY, [1, 1], eps=2.5, p=np.inf)
    assert r2.T == pytest.approx(5.0, abs=1e-9)
    assert rinf.T == pytest.approx(6.25, abs=1e-9)


def test_horizon_initial_violation_and_censoring():
    t = np.linspace(0, 10, 11)
    dY = np.full((11, 1), 0.5)
    r = equivalence_horizon(t, dY, [1.0], eps=0.4, p=2.0)
    assert r.initial_violation and r.T == 0.0 and r.event
    r = equivalence_horizon(t, dY, [1.0], eps=0.6, p=2.0)
    assert r.censored and not r.event and r.T == 10.0 and np.isinf(r.T_upper)
    r = equivalence_horizon(t, dY, [1.0], eps=0.6, p=2.0, H_obs=10.0)
    assert r.H_obs == 10.0


def test_horizon_monotone_in_tolerance():
    for _ in range(20):
        t, Ya = random_traj()
        _, Yb = random_traj()
        eps = np.linspace(0.0, 5.0, 41)
        res = equivalence_horizons(t, Ya - Yb, W3, eps, p=2.0)
        T = np.array([r.T for r in res])
        assert np.all(np.diff(T) >= -1e-9)


def test_horizon_consistent_with_running_indicator():
    for _ in range(20):
        t, Ya = random_traj()
        _, Yb = random_traj()
        dY = Ya - Yb
        eps = RNG.uniform(0.5, 3.0)
        r = equivalence_horizon(t, dY, W3, eps, p=np.inf)
        if r.event and not r.initial_violation:
            assert max_divergence(t, dY, W3, np.inf, r.T) == pytest.approx(eps, rel=1e-6)
            assert max_divergence(t, dY, W3, np.inf, r.T_lower) <= eps + 1e-12
        elif r.censored:
            assert max_divergence(t, dY, W3, np.inf) <= eps + 1e-12


def test_horizon_confirm_rule_ignores_isolated_outlier():
    t = np.arange(8.0)
    d = np.array([0.0, 0.1, 0.9, 0.1, 0.2, 0.7, 0.8, 0.9])[:, None]
    r1 = equivalence_horizon(t, d, [1.0], eps=0.5, p=2.0, confirm=1)
    r2 = equivalence_horizon(t, d, [1.0], eps=0.5, p=2.0, confirm=2)
    assert r1.T == pytest.approx(1.5)
    assert r2.T_lower == 4.0 and r2.T_upper == 5.0
    assert r2.T == pytest.approx(4.6)


def test_horizon_monotone_in_horizon_window():
    t, Ya = random_traj()
    _, Yb = random_traj()
    tg, A, B, H = align_pair(t, Ya, t, Yb, horizon=50.0)
    r_short = equivalence_horizon(tg, A - B, W3, 1.0, p=2.0)
    r_long = equivalence_horizon(t, Ya - Yb, W3, 1.0, p=2.0)
    if r_short.event:
        assert r_long.event and r_long.T == pytest.approx(r_short.T)
    else:
        assert r_long.T >= r_short.T - 1e-12


# ---------------------------------------------------------------- alignment ----------------
def test_align_pair_no_extrapolation():
    ta = np.array([0.0, 1.0, 2.0, 3.0])
    tb = np.array([0.0, 1.5, 2.5])
    Ya = np.c_[ta, ta]
    Yb = np.c_[tb, -tb]
    g, A, B, H = align_pair(ta, Ya, tb, Yb)
    assert H == 2.5
    assert g[0] == 0.0 and g[-1] == 2.5
    assert np.allclose(A[:, 0], g) and np.allclose(B[:, 1], -g)
    with pytest.raises(ValueError):
        align_pair(np.array([1.0, 2.0]), np.ones((2, 1)), tb, Yb[:, :1])


# ---------------------------------------------------------------- robust divergence --------
def test_robust_divergence_and_horizon():
    t = np.linspace(0, 10, 21)
    d1 = (0.05 * t)[:, None]
    d2 = (0.08 * t)[:, None]
    d3 = (0.02 * t)[:, None]
    tg, Drob = robust_divergence([t, t, t], [d1, d2, d3], [1.0], p=2.0)
    assert np.allclose(Drob, 0.08 * tg)
    res = [equivalence_horizon(t, d, [1.0], 0.4, p=2.0) for d in (d1, d2, d3)]
    rob = robust_horizon(res)
    assert rob.event and rob.T == pytest.approx(5.0)
    # robust equivalence over [0, H] iff max robust divergence <= eps
    assert (Drob[tg <= 4.0].max() <= 0.4) and (Drob[tg <= 6.0].max() > 0.4)


def test_robust_horizon_censoring_logic():
    t1 = np.linspace(0, 4, 5)
    t2 = np.linspace(0, 10, 11)
    r_cens = equivalence_horizon(t1, np.zeros((5, 1)), [1.0], 0.5)         # censored at 4
    r_evt = equivalence_horizon(t2, (0.1 * t2)[:, None], [1.0], 0.5)       # event at 5
    rob = robust_horizon([r_cens, r_evt])
    assert rob.censored and rob.T == 4.0 and rob.T_upper == 6.0
    r_evt_early = equivalence_horizon(t2, (0.2 * t2)[:, None], [1.0], 0.5)  # event at 2.5
    rob = robust_horizon([r_cens, r_evt_early])
    assert rob.event and rob.T == pytest.approx(2.5)


# ---------------------------------------------------------------- ambiguity ----------------
def test_diameter_inf_norm_equals_component_range():
    Y = RNG.normal(size=(500, 3))
    w = np.array([1.0, 2.0, 0.5])
    brute = max(weighted_norm(Y[i] - Y, w, np.inf).max() for i in range(len(Y)))
    assert prognostic_diameter(Y, w, np.inf) == pytest.approx(brute)


def test_diameter_2_norm_hull_equals_brute_force():
    Y = RNG.normal(size=(400, 3))
    w = np.array([1.0, 2.0, 0.5])
    brute = max(weighted_norm(Y[i] - Y, w, 2.0).max() for i in range(len(Y)))
    assert prognostic_diameter(Y, w, 2.0) == pytest.approx(brute)


def test_trajectory_diameter_is_max_over_nodes():
    Y = RNG.normal(size=(60, 7, 3))
    prof = diameter_profile(Y, W3, 2.0)
    assert prognostic_diameter(Y, W3, 2.0) == pytest.approx(prof.max())


def test_nested_masks_and_monotone_diameter():
    Y = RNG.normal(size=(2000, 3))
    c1 = Y[:, 0] > -1.0
    c2 = np.abs(Y[:, 1]) < 1.0
    c3 = Y[:, 2] < 0.5
    masks = nested_masks([c1, c2, c3])
    for a, b in zip(masks[:-1], masks[1:]):
        assert np.all(b <= a)
    diams = np.array([prognostic_diameter(Y[m], W3, np.inf) for m in masks])
    assert np.all(np.diff(diams) <= 1e-12)
    G = relative_ambiguity_reduction(diams)
    assert G[0] == 0.0 and np.all(np.diff(G) >= -1e-12)


def test_chebyshev_radius_inf():
    Y = RNG.uniform(size=(300, 3))
    r, c = chebyshev_radius_inf(Y, W3)
    assert r == pytest.approx(0.5 * prognostic_diameter(Y, W3, np.inf))
    assert weighted_norm(Y - c, W3, np.inf).max() <= r + 1e-12


def test_certify_pair_statuses():
    base = np.zeros((1, 5, 3))
    A = base + RNG.uniform(-1e-4, 1e-4, (40, 5, 3))
    B = base + RNG.uniform(-1e-4, 1e-4, (30, 5, 3))
    assert certify_pair(A, B, W3, eps=1.0, p=2.0)["status"] == "equivalent"
    assert certify_pair(A, B + 0.1, W3, eps=1.0, p=2.0)["status"] == "non-equivalent"
    C = np.concatenate([B, B + 0.1])
    assert certify_pair(A, C, W3, eps=1.0, p=2.0)["status"] == "undetermined"
    assert certify_pair(A[:0], B, W3, eps=1.0)["status"] == "inconsistent"


def test_pairwise_divergence_quantile_all_pairs_and_limits():
    rng = np.random.default_rng(3)
    Y = rng.normal(size=(12, 4, 3))                               # 12 trajectories, 4 nodes, 3 components
    w = np.array([1.0, 0.5, 2.0])
    i, j = np.triu_indices(12, 1)
    brute = np.abs((Y[i] - Y[j]) * w).reshape(len(i), -1).max(axis=1)
    assert pairwise_divergence_quantile(Y, w, q=0.95, p=np.inf) == pytest.approx(np.quantile(brute, 0.95))
    # q = 1 is the sample diameter of the trajectory set
    assert pairwise_divergence_quantile(Y, w, q=1.0, p=np.inf) == pytest.approx(prognostic_diameter(Y, w, p=np.inf))
    assert np.isnan(pairwise_divergence_quantile(Y[:1], w))


def test_pairwise_divergence_quantile_is_size_consistent():
    # the sample diameter grows with the sample size, the pairwise quantile does not
    rng = np.random.default_rng(5)
    w = np.ones(2)
    small, large = rng.normal(size=(40, 2)), rng.normal(size=(4000, 2))
    q_small = pairwise_divergence_quantile(small, w, q=0.9, n_pairs=10_000, rng=1)
    q_large = pairwise_divergence_quantile(large, w, q=0.9, n_pairs=10_000, rng=1)
    assert prognostic_diameter(large, w, p=np.inf) > prognostic_diameter(small, w, p=np.inf)
    assert abs(q_large - q_small) < 0.35 * q_large



def test_common_origin_of_replicate_pairs():
    from epepd.analysis import common_origin
    # cell b starts its record later: the common origin is its first test, matched within the window
    t_a = np.array([0.3, 4.7, 56.9, 104.2])
    t_b = np.array([56.8, 104.0, 150.0])
    assert common_origin(t_a, t_b, window=3.0) == (2, 0)
    assert common_origin(t_b, t_a, window=3.0) == (0, 2)
    # earliest common time wins, nearest partner test within the window
    assert common_origin([0.0, 10.0], [9.0, 10.5, 0.5]) == (0, 2)
    # the earliest co-timed pair, even when another test of b is nearer to the same test of a
    assert common_origin([5.0], [2.5, 5.5]) == (0, 0)
    # equal common time: the smaller time difference
    assert common_origin([5.0, 6.0], [6.0]) == (1, 0)
    # never tested together
    assert common_origin([4.7, 104.2, 202.0], [43.9, 214.2, 321.9], window=3.0) is None
    assert common_origin([1.0], [], window=3.0) is None
