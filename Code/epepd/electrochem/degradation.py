"""Reduced-order electrochemical degradation model with a passivation-memory state.

State of a cell (charges in Ah, fractions dimensionless, times in days)
-------------------------------------------------------------------
    L      lithium inventory consumed by SEI growth (cumulative)
    ell    passivation state: effective thickness of the intact SEI, expressed as the lithium it
           contains (Ah); it sets the SEI growth rate and is thinned (renewed) by cycling
    m_p    loss of active material of the positive electrode (fraction of the BoL capacity)
    m_n    loss of active material of the negative electrode (fraction of the BoL capacity)
    L_n    lithium lost together with negative-electrode material
    X      exposure accumulators used by the resistance-growth law: time at rest at high SoC,
           time on float at 4.2 V, throughput with CC charging and with CC-CV charging

Electrode-level state used by the observation model (:mod:`.performance`):
    n_Li = n_Li0 - L - L_n,   C_p = C_p0 (1 - m_p),   C_n = C_n0 (1 - m_n).

Kinetics (time t in days, throughput Q in Ah, both current directions counted, Q_nom = 3 Ah)
--------------------------------------------------------------------------------------------
SEI growth limited by solvent diffusion through the passivating layer (parabolic law):
    storage (c = rest at 90 % SoC or float at 4.2 V):  dL/dt = d ell/dt = k_c^2 / (2 ell)        (1)
    cycling (charge mode CC or CC-CV):                  dL/dt = k_cyc,m^2 / (2 ell)              (2)
                                                       d ell/dt = k_cyc,m^2 / (2 ell) - gamma J ell
    with J = dQ/dt and k_cyc,CCCV = k_cv k_cyc. gamma > 0 represents mechanical renewal of the SEI
    by cycling (cracking and re-exposure of fresh surface): the intact layer is thinned, so that
    SEI growth during later storage restarts faster. With gamma = 0, ell = ell_0 + L and the
    passivation state is a function of the observable lithium loss.
Loss of active material, driven by throughput and coupled to SEI growth:
    dm_x = a_x dQ / (2 Q_nom) + b_x dL / Q_nom,       x = p, n                                  (3)
    dL_n = theta_n C_n0 d m_n                         lithium trapped in lost graphite
The products (1 - m_x) are integrated exactly in multiplicative form, so m_x < 1 always.

Integration: storage blocks are integrated exactly (ell^2 grows linearly in time); cycling blocks
by Strang splitting of the exact growth step and the exact renewal step with sub-steps of at most
``h_max`` days (second order in h; verified against an implicit Runge-Kutta reference solution).
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass, fields, replace

import numpy as np

Q_NOM = 3.0

# Protocols of the Oxford groups: cycling-block and storage-block durations (days), storage condition
PROTOCOLS = {
    1: dict(cycle_days=1.0, store_days=5.0, storage="rest", charge="CC", rate=0.5),
    2: dict(cycle_days=1.0, store_days=5.0, storage="rest", charge="CC", rate=0.25),
    3: dict(cycle_days=2.0, store_days=10.0, storage="rest", charge="CC", rate=0.5),
    4: dict(cycle_days=2.0, store_days=10.0, storage="rest", charge="CC", rate=0.25),
    5: dict(cycle_days=np.inf, store_days=0.0, storage="rest", charge="CC", rate=0.5),
    6: dict(cycle_days=0.0, store_days=np.inf, storage="rest", charge="none", rate=0.0),
    7: dict(cycle_days=1.0, store_days=5.0, storage="rest", charge="CCCV", rate=0.5),
    8: dict(cycle_days=2.0, store_days=10.0, storage="rest", charge="CCCV", rate=0.5),
    9: dict(cycle_days=1.0, store_days=5.0, storage="float", charge="CCCV", rate=0.5),
    10: dict(cycle_days=2.0, store_days=10.0, storage="float", charge="CCCV", rate=0.5),
}
RPT_DAYS = 3.0      # duration attributed to the reference performance test (low-rate cycling)
EXPOSURES = ("t_rest", "t_float", "Q_cc", "Q_cccv")


@dataclass(frozen=True)
class Params:
    k_rest: float = 0.006       # SEI growth constant, storage at 90 % SoC            [Ah day^-1/2]
    k_float: float = 0.008      # SEI growth constant, float at 4.2 V                  [Ah day^-1/2]
    k_cyc: float = 0.02         # SEI growth constant during cycling (CC charge)       [Ah day^-1/2]
    k_cv: float = 1.0           # multiplier of k_cyc for CC-CV charging               [-]
    gamma: float = 0.0          # SEI renewal per Ah of throughput                     [Ah^-1]
    ell_init: float = 0.05      # passivation state at the start of the test           [Ah]
    a_p: float = 1e-4           # PE active-material loss per equivalent full cycle    [-]
    a_n: float = 1e-4           # NE active-material loss per equivalent full cycle    [-]
    b_p: float = 0.0            # PE loss per SEI lithium loss (per Q_nom)             [-]
    b_n: float = 0.0            # NE loss per SEI lithium loss (per Q_nom)             [-]
    theta_n: float = 0.5        # lithiation of lost graphite (fixed)                  [-]

    def as_vector(self, names) -> np.ndarray:
        return np.array([getattr(self, n) for n in names], float)

    def with_vector(self, names, x) -> "Params":
        return replace(self, **{n: float(v) for n, v in zip(names, x)})

    def to_dict(self) -> dict:
        return asdict(self)


PARAM_NAMES = [f.name for f in fields(Params)]


@dataclass
class State:
    L: float = 0.0
    ell: float = 0.05
    m_p: float = 0.0
    m_n: float = 0.0
    L_n: float = 0.0
    t_rest: float = 0.0
    t_float: float = 0.0
    Q_cc: float = 0.0
    Q_cccv: float = 0.0

    def copy(self) -> "State":
        return State(**asdict(self))

    def as_array(self) -> np.ndarray:
        return np.array([self.L, self.ell, self.m_p, self.m_n, self.L_n])

    def exposures(self) -> np.ndarray:
        return np.array([self.t_rest, self.t_float, self.Q_cc, self.Q_cccv])


# ---------------------------------------------------------------------------------- blocks
# A schedule is a list of blocks (kind, duration_days, throughput_Ah, storage, charge):
#   kind "store": storage at "rest" (90 % SoC) or "float" (4.2 V)
#   kind "cyc"  : cycling with the given throughput, charge mode "CC" or "CCCV"
#   kind "mark" : zero-length marker (an RPT) at which the state is recorded


def _lam(s: State, p: Params, dQ: float, dL: float, C_n0: float) -> None:
    dm_p = p.a_p * dQ / (2 * Q_NOM) + p.b_p * dL / Q_NOM
    dm_n = p.a_n * dQ / (2 * Q_NOM) + p.b_n * dL / Q_NOM
    if dm_n > 0:
        f = math.exp(-dm_n)
        s.L_n += p.theta_n * C_n0 * (1.0 - s.m_n) * (1.0 - f)
        s.m_n = 1.0 - (1.0 - s.m_n) * f
    if dm_p > 0:
        s.m_p = 1.0 - (1.0 - s.m_p) * math.exp(-dm_p)


def _store(s: State, p: Params, T: float, storage: str, C_n0: float) -> None:
    if T <= 0:
        return
    k = p.k_float if storage == "float" else p.k_rest
    e1 = math.sqrt(s.ell * s.ell + k * k * T)
    dL = e1 - s.ell
    s.L += dL
    s.ell = e1
    _lam(s, p, 0.0, dL, C_n0)
    if storage == "float":
        s.t_float += T
    else:
        s.t_rest += T


def _cycle(s: State, p: Params, T: float, Q: float, charge: str, C_n0: float, h_max: float) -> None:
    if T <= 0 and Q <= 0:
        return
    k = p.k_cyc * (p.k_cv if charge == "CCCV" else 1.0)
    L0 = s.L
    if T > 0:
        n = max(1, int(math.ceil(T / h_max)))
        h = T / n
        J = Q / T
        dec_half = math.exp(-0.5 * p.gamma * J * h)
        kk = k * k * h
        for _ in range(n):
            s.ell *= dec_half
            e1 = math.sqrt(s.ell * s.ell + kk)
            s.L += e1 - s.ell
            s.ell = e1 * dec_half
    else:                         # throughput without duration: renewal only
        s.ell *= math.exp(-p.gamma * Q)
    _lam(s, p, Q, s.L - L0, C_n0)
    if charge == "CCCV":
        s.Q_cccv += Q
    else:
        s.Q_cc += Q


def simulate(schedule, p: Params, s0: State | None = None, C_n0: float = 3.2, h_max: float = 0.25):
    """Run a schedule; return the states at the "mark" blocks (copies) and the final state."""
    s = (s0 or State(ell=p.ell_init)).copy()
    marks = []
    for kind, T, Q, storage, charge in schedule:
        if kind == "store":
            _store(s, p, T, storage, C_n0)
        elif kind == "cyc":
            _cycle(s, p, T, Q, charge, C_n0, h_max)
        elif kind == "mark":
            marks.append(s.copy())
        else:
            raise ValueError(kind)
    return marks, s


# ---------------------------------------------------------------------------------- schedules

def period_blocks(group: int, T: float, Q: float, prot: dict | None = None) -> list:
    """Blocks for an interval of duration T (days) with throughput Q (Ah) under the protocol of
    ``group``: whole cycling/storage periods with the duty fraction of the protocol, the
    throughput shared equally between the cycling blocks."""
    pr = prot or PROTOCOLS[group]
    cd, sd = pr["cycle_days"], pr["store_days"]
    if T <= 0:
        return [("cyc", 0.0, Q, pr["storage"], pr["charge"] if pr["charge"] != "none" else "CC")] if Q > 0 else []
    if np.isinf(cd):                                    # continuous cycling
        return [("cyc", T, Q, pr["storage"], pr["charge"])]
    if np.isinf(sd) or cd == 0:                         # calendar aging (throughput of RPTs only)
        tc = min(RPT_DAYS, T) if Q > 0 else 0.0
        return ([("cyc", tc, Q, pr["storage"], "CC")] if Q > 0 else []) + [("store", T - tc, 0.0, pr["storage"], "")]
    n = max(1, int(round(T / (cd + sd))))
    tc, ts = T * cd / (cd + sd) / n, T * sd / (cd + sd) / n
    out = []
    for _ in range(n):
        out.append(("cyc", tc, Q / n, pr["storage"], pr["charge"]))
        out.append(("store", ts, 0.0, pr["storage"], ""))
    return out


def schedule_from_times(group: int, t_days, Ah_cum, mark_mask=None, prot: dict | None = None) -> list:
    """Schedule reproducing the measured elapsed time and throughput between consecutive time
    points (starting from t = 0, Ah = 0); a "mark" is placed at every time point flagged in
    ``mark_mask`` (default: all)."""
    t = np.r_[0.0, np.asarray(t_days, float)]
    q = np.r_[0.0, np.asarray(Ah_cum, float)]
    mk = np.ones(len(t) - 1, bool) if mark_mask is None else np.asarray(mark_mask, bool)
    sched = []
    for i in range(1, len(t)):
        sched += period_blocks(group, max(t[i] - t[i - 1], 0.0), max(q[i] - q[i - 1], 0.0), prot)
        if mk[i - 1]:
            sched.append(("mark", 0.0, 0.0, "", ""))
    return sched


def protocol_schedule(group: int, horizon_days: float, ah_per_cycling_day: float, rpt_every_days: float = 50.0,
                      ah_per_rpt: float = 18.0, mark_every_days: float | None = None, prot: dict | None = None) -> list:
    """Nominal future schedule of a protocol (counterfactual futures): periods of the protocol of
    ``group`` with the given throughput per cycling day, an RPT throughput every ``rpt_every_days``
    and state marks every ``mark_every_days`` (default: at the RPTs). The first mark is the origin."""
    pr = prot or PROTOCOLS[group]
    cd, sd = pr["cycle_days"], pr["store_days"]
    step = mark_every_days or rpt_every_days
    sched = [("mark", 0.0, 0.0, "", "")]
    t = 0.0
    while t < horizon_days - 1e-9:
        T = min(step, horizon_days - t)
        if np.isinf(cd):
            Q = ah_per_cycling_day * T
        elif cd == 0:
            Q = ah_per_rpt * T / rpt_every_days
        else:
            Q = ah_per_cycling_day * T * cd / (cd + sd) + ah_per_rpt * T / rpt_every_days
        sched += period_blocks(group, T, Q, pr)
        sched.append(("mark", 0.0, 0.0, "", ""))
        t += T
    return sched


def mixed_protocol_schedule(horizon_days: float, duty: float, cccv_share: float, float_share: float,
                            ah_per_cycling_day: float, ah_per_rpt: float = 18.0, rpt_every_days: float = 50.0,
                            mark_every_days: float | None = None, period_days: float = 6.0) -> list:
    """Schedule of a generic protocol defined by continuous descriptors (sensitivity analyses):
    periods of ``period_days`` with a cycling fraction ``duty``; the cycling time is split between
    CC and CC-CV charging (share ``cccv_share``) and the storage time between rest at 90 % SoC and
    float at 4.2 V (share ``float_share``). Reference-test throughput is added at the rate
    ``ah_per_rpt / rpt_every_days`` (as a short CC block when duty = 0). Marks every
    ``mark_every_days`` (default: only at the end); the first mark is the origin."""
    duty = float(np.clip(duty, 0.0, 1.0))
    step = mark_every_days or horizon_days
    sched = [("mark", 0.0, 0.0, "", "")]
    t = 0.0
    while t < horizon_days - 1e-9:
        T = min(step, horizon_days - t)
        n = max(1, int(round(T / period_days)))
        tp = T / n
        q_rpt = ah_per_rpt * tp / rpt_every_days
        for _ in range(n):
            tc, ts = tp * duty, tp * (1.0 - duty)
            q_cyc = ah_per_cycling_day * tc + q_rpt
            if tc > 0:
                if cccv_share < 1.0:
                    sched.append(("cyc", tc * (1 - cccv_share), q_cyc * (1 - cccv_share), "rest", "CC"))
                if cccv_share > 0.0:
                    sched.append(("cyc", tc * cccv_share, q_cyc * cccv_share, "rest", "CCCV"))
            elif q_rpt > 0:
                sched.append(("cyc", 0.0, q_rpt, "rest", "CC"))
            if ts > 0:
                if float_share < 1.0:
                    sched.append(("store", ts * (1 - float_share), 0.0, "rest", ""))
                if float_share > 0.0:
                    sched.append(("store", ts * float_share, 0.0, "float", ""))
        sched.append(("mark", 0.0, 0.0, "", ""))
        t += T
    return sched


def electrode_state(s: State, C_p0: float, C_n0: float, n_Li0: float) -> tuple[float, float, float]:
    """(C_p, C_n, n_Li) of a model state."""
    return C_p0 * (1 - s.m_p), C_n0 * (1 - s.m_n), n_Li0 - s.L - s.L_n


def lithium_balance_error(s: State, C_p0: float, C_n0: float, n_Li0: float) -> float:
    """Conservation check: n_Li + L + L_n - n_Li0 (zero up to rounding)."""
    return float(electrode_state(s, C_p0, C_n0, n_Li0)[2] + s.L + s.L_n - n_Li0)
