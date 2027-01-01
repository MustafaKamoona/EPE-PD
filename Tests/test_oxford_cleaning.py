"""Tests of the Oxford record cleaning, segment classification and guide transcription."""
import numpy as np
import pandas as pd
import pytest

from epepd.data import oxford
from epepd.data.oxford_guide import expected_rpts, procedure_of


def _record(n_steps=4, n_per=50, dt=1 / 60):
    """Synthetic Maccor-like record: alternating rest / discharge steps with consistent clocks."""
    rows = []
    t = 0.0
    for k in range(n_steps):
        step = k + 1
        I = 0.0 if k % 2 == 0 else -1.5
        for i in range(n_per):
            rows.append(dict(Cyc=0.0, Step=float(step), TestTime=t, StepTime=i * dt, Amphr=abs(I) * i * dt / 60,
                             Watthr=abs(I) * 3.7 * i * dt / 60, Amps=I, Volts=4.0 - 0.001 * i if I else 4.1,
                             Temp1=24.0))
            t += dt
    return pd.DataFrame(rows)


def test_clean_record_keeps_clean_data():
    df = _record()
    out, d = oxford.clean_record(df)
    assert len(out) == len(df)
    assert d["n_rows_sentinel"] == d["n_rows_nonfinite"] == d["n_rows_implausible"] == 0
    assert d["n_rows_isolated_corrupt"] == 0 and d["n_rows_out_of_order"] == 0


def test_clean_record_removes_bit_corrupted_time():
    df = _record()
    df.loc[60, "TestTime"] = 5.4e-308          # tiny positive value inside a step
    df.loc[120, "StepTime"] = 5.2e-193          # corrupted step time
    df.loc[130, "TestTime"] = -3.1e-294         # negative tiny value
    out, d = oxford.clean_record(df)
    assert len(out) == len(df) - 3
    assert np.all(np.diff(out.TestTime.to_numpy()) > 0)


def test_clean_record_removes_isolated_current_spike_but_not_step_change():
    df = _record()
    df.loc[75, "Amps"] = 0.0                    # isolated spike inside the discharge step 2
    out, d = oxford.clean_record(df)
    assert d["n_rows_isolated_corrupt"] == 1
    # the legitimate current change at the step boundary (rest -> discharge) is kept
    assert int((out.Step.diff().fillna(0) != 0).sum()) == 3


def test_clean_record_sentinel_rows_and_throughput_estimate():
    df = _record()
    frag = df.iloc[50:100].copy()               # a discharge fragment written again with corrupted fields
    frag["Cyc"] = oxford.SENTINEL_CYC
    frag["TestTime"] = 1.325814e15
    frag["Amps"] = -0.546883
    df2 = pd.concat([frag, df], ignore_index=True)
    out, d = oxford.clean_record(df2)
    assert d["n_rows_sentinel"] == 50
    assert len(out) == len(df)
    expected = frag.Amphr.iloc[-1] - frag.Amphr.iloc[0]
    assert d["Ah_dis_sentinel"] == pytest.approx(expected)
    assert d["Ah_ch_sentinel"] == 0.0


def test_clean_record_cycle_counter_stored_as_empty_cells():
    df = _record()
    df["Cyc"] = [np.array([]) for _ in range(len(df))]      # MATLAB cell array with empty entries
    out, d = oxford.clean_record(df)
    assert len(out) == len(df) and d["n_rows_sentinel"] == 0


def test_clean_record_temperature_alias_and_invalid_values():
    df = _record().rename(columns={"Temp1": "Temp"})
    df.loc[10, "Temp"] = 8.9e296
    out, d = oxford.clean_record(df)
    assert d["temperature_column"] == "Temp1"
    assert np.isnan(out.Temp1.iloc[10]) and d["n_temperature_invalid"] == 1


def test_isolated_deviation_blocks_up_to_three_rows():
    x = np.arange(20.0)
    x[5] = 1e3
    x[10:12] = -50.0
    same = np.ones(20, dtype=bool)
    f = oxford._isolated_deviation(x - np.arange(20.0), same, tol=0.05)
    assert set(np.flatnonzero(f)) == {5, 10, 11}


def test_classify_signatures():
    s = pd.DataFrame(dict(
        I_mean=[0.0, -0.125, 0.12, -1.5, -1.5, 1.5, -10.0],
        I_min=[0.0, -0.127, 0.05, -1.501, -1.502, 1.499, -10.0],
        I_max=[0.0, -0.123, 0.126, -1.499, -1.498, 1.501, -9.99],
        dur=[60.0, 560.0, 600.0, 110.0, 0.6, 0.6, 0.6],
        V1=[4.1, 2.5, 4.2, 2.5, 3.6, 3.7, 3.4]))
    k = oxford.classify(s)
    assert list(k) == ["rest", "pocv_dis", "pocv_ch", "dis_C2", "pulse_dis", "pulse_ch", "pulse_10A"]


def test_segments_robust_to_single_sample_current_excursion():
    """A C/24 discharge whose first sample is at zero current is still a pseudo-OCV discharge."""
    n = 30000
    I = np.full(n, -0.125)
    I[0] = 0.0
    I[5000] = -0.145                                    # one current spike
    df = pd.DataFrame(dict(Step=np.full(n, 8.0), TestTime=np.arange(n) / 20.0, Amps=I,
                           Volts=np.linspace(4.15, 2.5, n), Temp1=24.0, Amphr=np.arange(n) * 0.125 / 1200,
                           Watthr=np.arange(n) * 0.45 / 1200))
    s = oxford.segments(df)
    assert list(s.kind) == ["pocv_dis"]


@pytest.mark.parametrize("label,n", [("BoL RPT", 1), ("Profile", 0), ("RPT 1", 1), ("Profile + RPT1-RPT4", 4),
                                     ("Profile+RPT10-15", 6), ("RPT 19 RPT 20", 2), ("RPT15 & RPT16", 2),
                                     ("RPT12 + CCCV", 1), ("EoL RPT7", 1), ("CCCV", 0), ("-", np.nan), ("EoL", np.nan)])
def test_expected_rpts(label, n):
    v = expected_rpts(label)
    assert (np.isnan(v) and np.isnan(n)) or v == n


@pytest.mark.parametrize("name,proc", [("TPG1.4 - Cell 15", "TPG1.4"), ("TPG7.EoL-Cell4", "TPG7.EoL"),
                                       ("TPG5.13EoL-Cell16", "TPG5.13"), ("TPG3 - Cell 14", "TPG3"),
                                       ("TPG3.8-cell14", "TPG3.8")])
def test_procedure_of(name, proc):
    assert procedure_of(name) == proc
