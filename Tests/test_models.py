"""Tests of the electrochemical models on synthetic inputs (no measured data are used here)."""
import math

import numpy as np
import pytest

from epepd.analysis.knee import detect_knee
from epepd.electrochem import degradation as dg
from epepd.electrochem.dma import ElectrodeBalance, degradation_modes, fit_pocv

P = dg.Params(k_rest=0.002, k_float=0.003, k_cyc=0.004, k_cv=2.0, gamma=0.003, ell_init=0.01,
              a_p=1e-4, a_n=3e-4, b_p=1.5, b_n=2.0, theta_n=0.5)


# ------------------------------------------------------------------ degradation dynamics

def test_storage_step_matches_parabolic_closed_form():
    T = 37.0
    _, s = dg.simulate([("store", T, 0.0, "rest", "")], P)
    ell1 = math.sqrt(P.ell_init ** 2 + P.k_rest ** 2 * T)
    assert s.L == pytest.approx(ell1 - P.ell_init, rel=1e-12)
    assert s.ell == pytest.approx(ell1, rel=1e-12)
    assert s.t_rest == T


def test_storage_is_additive_in_time():
    _, a = dg.simulate([("store", 10.0, 0.0, "float", ""), ("store", 25.0, 0.0, "float", "")], P)
    _, b = dg.simulate([("store", 35.0, 0.0, "float", "")], P)
    assert np.allclose(a.as_array(), b.as_array(), rtol=1e-12, atol=1e-15)


def test_cycling_without_renewal_follows_the_parabolic_law():
    p = dg.Params(**{**P.to_dict(), "gamma": 0.0})
    T = 20.0
    _, s = dg.simulate([("cyc", T, 60.0, "rest", "CC")], p)
    ell1 = math.sqrt(p.ell_init ** 2 + p.k_cyc ** 2 * T)
    assert s.L == pytest.approx(ell1 - p.ell_init, rel=1e-10)
    assert s.ell == pytest.approx(p.ell_init + s.L, rel=1e-10)       # gamma = 0: ell = ell_0 + L


def test_renewal_creates_a_latent_state_that_changes_the_future():
    """Two histories with the same lithium loss but different passivation states diverge later."""
    sched_a = [("cyc", 30.0, 120.0, "rest", "CC")]
    _, a = dg.simulate(sched_a, P)
    # storage-only history tuned to the same lithium loss
    T = ((P.ell_init + a.L) ** 2 - P.ell_init ** 2) / P.k_rest ** 2
    _, b = dg.simulate([("store", T, 0.0, "rest", "")], P)
    assert b.L == pytest.approx(a.L, rel=1e-10)
    assert a.ell < b.ell                                               # cycling thinned the SEI
    future = [("store", 100.0, 0.0, "rest", "")]
    _, a2 = dg.simulate(future, P, s0=a)
    _, b2 = dg.simulate(future, P, s0=b)
    assert a2.L - a.L > b2.L - b.L                                     # faster regrowth after renewal


def test_states_are_monotone_bounded_and_conserve_lithium():
    rng = np.random.default_rng(0)
    sched = []
    for _ in range(40):
        if rng.random() < 0.5:
            sched.append(("store", float(rng.uniform(0, 10)), 0.0, str(rng.choice(["rest", "float"])), ""))
        else:
            sched.append(("cyc", float(rng.uniform(0, 3)), float(rng.uniform(0, 30)), "rest",
                          str(rng.choice(["CC", "CCCV"]))))
        sched.append(("mark", 0.0, 0.0, "", ""))
    marks, _ = dg.simulate(sched, P)
    X = np.array([[m.L, m.m_p, m.m_n, m.L_n] for m in marks])
    assert np.all(np.diff(X, axis=0) >= -1e-15)
    assert np.all((X[:, 1:3] >= 0) & (X[:, 1:3] < 1))
    for m in marks:
        assert abs(dg.lithium_balance_error(m, 3.1, 3.3, 3.0)) < 1e-12


def test_operator_splitting_is_second_order():
    sched = [("cyc", 4.0, 80.0, "rest", "CC")]
    ref = dg.simulate(sched, P, h_max=4.0 / 4096)[1].L
    err = [abs(dg.simulate(sched, P, h_max=h)[1].L - ref) for h in (0.5, 0.25, 0.125)]
    orders = np.log2(np.array(err[:-1]) / np.array(err[1:]))
    assert np.all(orders > 1.8)


def test_schedule_reproduces_elapsed_time_and_throughput():
    t = np.array([5.0, 17.0, 40.0, 41.0])
    Ah = np.array([10.0, 40.0, 95.0, 95.0])
    for g in (1, 5, 6, 9):
        sched = dg.schedule_from_times(g, t, Ah)
        assert sum(b[1] for b in sched) == pytest.approx(t[-1])
        assert sum(b[2] for b in sched) == pytest.approx(Ah[-1])
        assert sum(b[0] == "mark" for b in sched) == len(t)


# ------------------------------------------------------------------ degradation-mode analysis

def _U_p(s):
    s = np.asarray(s, float)
    return 4.35 - 0.95 * s - 0.06 * np.tanh((s - 0.55) / 0.04)


def _U_n(s):
    s = np.asarray(s, float)
    return 0.09 + 0.25 * s ** 3 + 0.035 * np.tanh((s - 0.35) / 0.03) + 0.03 * np.tanh((s - 0.7) / 0.03)


@pytest.mark.parametrize("ends", [(0.08, 0.93, 0.03, 0.86), (0.15, 0.90, 0.10, 0.80)])
def test_electrode_balance_recovers_known_parameters(ends):
    model = ElectrodeBalance(_U_p, _U_n, "dis")
    Q_end = 2.7
    Q = np.linspace(0.0, Q_end, 400)
    V = model.voltage(Q, ends, Q_end)
    res = fit_pocv(Q, V, model)
    C_p, C_n, n_Li = ElectrodeBalance.to_physical(ends, Q_end, "dis")
    assert res.rmse_mV < 0.05
    assert res.C_p == pytest.approx(C_p, rel=1e-3)
    assert res.C_n == pytest.approx(C_n, rel=1e-3)
    assert res.n_Li == pytest.approx(n_Li, rel=1e-3)


def test_degradation_modes_relative_to_reference():
    ref = dict(C_p=3.2, C_n=3.4, n_Li=3.0)
    out = degradation_modes([dict(C_p=2.88, C_n=3.06, n_Li=2.7)], ref)[0]
    assert out["LAM_PE"] == pytest.approx(0.1)
    assert out["LAM_NE"] == pytest.approx(0.1)
    assert out["LLI"] == pytest.approx(0.1)


# ------------------------------------------------------------------ knee detection

def test_knee_detected_on_piecewise_linear_trajectory():
    x = np.linspace(0, 1000, 60)
    y = 1.0 - 1e-4 * x - 8e-4 * np.maximum(x - 600, 0)
    y = y + np.random.default_rng(1).normal(0, 1e-3, x.size)
    k = detect_knee(x, y)
    assert k.has_knee
    assert 520 <= k.knee_point <= 680
    assert k.knee_onset <= k.knee_point


def test_no_knee_on_linear_trajectory():
    x = np.linspace(0, 1000, 60)
    y = 1.0 - 1e-4 * x + np.random.default_rng(2).normal(0, 1e-3, x.size)
    assert not detect_knee(x, y).has_knee


# ------------------------------------------------------------------ resistance reference

def _resistance_cell(t, i_R, R50):
    """Synthetic cell for the resistance-reference utilities (only the attributes they use)."""
    from types import SimpleNamespace
    return SimpleNamespace(t=np.asarray(t, float), i_R=np.asarray(i_R, int), R50=np.asarray(R50, float),
                           i_dma=np.array([0]), n_Li1=3.0)


def test_resistance_increments_share_the_reference_pulse_test():
    """When the first pulse test follows the anchor, measured and predicted increments are both taken
    since that test; a cell whose measured resistance follows the law exactly then has zero error."""
    from epepd.electrochem import rom_validation as rv
    t = np.array([0.0, 30.0, 60.0, 90.0, 120.0])
    L = 0.002 * t                                       # lithium consumed (Ah), linear in time
    marks = [dg.State(L=float(x)) for x in L]
    coef = np.array([0.05, 0.0, 0.0])                   # Ohm per unit of the consumed-lithium regressor
    true_dR = coef[0] * L / 3.0                          # increase since the anchor (t = 0)
    R0 = 0.040
    c = _resistance_cell(t, [2, 3, 4], R0 + true_dR[2:])  # pulses from t = 60 d only
    assert rv.reference_rpt(c, 0) == 2
    assert rv.reference_resistance(c, 0) == pytest.approx(R0 + true_dR[2])
    pred = rv.referenced_dR(c, marks, coef, "state", np.arange(5), 0)
    meas = rv.measured_dR(c, np.arange(5), 0)
    assert np.isnan(meas[0]) and meas[2] == 0.0          # unknown at the anchor, zero at the reference
    np.testing.assert_allclose(pred[2:], meas[2:], atol=1e-12)
    # the uncorrected comparison (prediction since the anchor) is biased by the increase before the reference
    assert _uncorrected_bias(c, marks, coef) == pytest.approx(true_dR[2])


def _uncorrected_bias(c, marks, coef):
    from epepd.electrochem import rom, rom_validation as rv
    idx = np.array([3, 4])
    return float(np.mean(rom.predict_dR(c, marks, coef, "state", idx) - rv.measured_dR(c, idx, 0)))


def test_resistance_reference_is_the_anchor_when_measured_or_interpolable():
    from epepd.electrochem import rom_validation as rv
    c = _resistance_cell([0.0, 30.0, 60.0], [0, 2], [0.040, 0.046])
    assert rv.reference_rpt(c, 0) == 0
    c = _resistance_cell([0.0, 30.0, 60.0], [0, 2], [0.040, 0.046])
    assert rv.reference_rpt(c, 1) == 1                   # between two pulse tests: interpolated
    assert rv.reference_resistance(c, 1) == pytest.approx(0.043)
