"""Virtual instruments (openpe.instruments) checked against analytic signals and the netlist/server paths."""
import math
import os

import numpy as np
import pytest

import openpe as pe
from openpe import instruments as I
from openpe.results import Results

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def sig(f=1000.0, amp=10.0, dc=0.0, n=20000, cycles=20, extra=None):
    t = np.linspace(0.0, cycles / f, n, endpoint=False)
    y = dc + amp * np.sin(2 * math.pi * f * t)
    data = {"V(out)": y, "I(R)": y / 5.0}
    data.update(extra or {})
    return Results(t, data)


def test_voltmeter_true_rms_and_dc():
    r = I.read(sig(amp=10.0), "voltmeter VM V(out)")
    assert r["rms"] == pytest.approx(10 / math.sqrt(2), rel=1e-3)
    assert r["mean"] == pytest.approx(0.0, abs=1e-6)
    dc = I.read(Results(np.linspace(0, 1, 100), {"V(a)": np.full(100, 12.0)}), "voltmeter V1 V(a)")
    assert dc["rms"] == pytest.approx(12.0)
    ac = I.read(sig(amp=10.0, dc=5.0), "voltmeter VM V(out) ac")
    assert ac["rms"] == pytest.approx(10 / math.sqrt(2), rel=1e-3)


def test_ammeter_matches_voltmeter_on_scaled_signal():
    r = I.read(sig(amp=10.0), "ammeter AM I(R)")
    assert r["rms"] == pytest.approx(2 / math.sqrt(2), rel=1e-3)


def test_wattmeter_and_power_analyzer_resistive_load():
    res = sig(amp=10.0)
    w = I.read(res, "wattmeter W V(out) I(R)")
    assert w["P"] == pytest.approx((10 / math.sqrt(2)) * (2 / math.sqrt(2)), rel=1e-3)        # = 10 W
    assert w["pf"] == pytest.approx(1.0, abs=1e-6)
    assert w["Q"] == pytest.approx(0.0, abs=1e-3)
    pa = I.read(res, "analyzer PA V(out) I(R) f0=1000")
    assert pa["f"] == pytest.approx(1000.0, rel=1e-3)
    assert pa["THD_V"] < 1e-6
    assert pa["P"] == pytest.approx(10.0, rel=1e-3)


def test_power_analyzer_reactive_power_and_pf():
    t = np.linspace(0, 20e-3, 20000, endpoint=False)
    v = 100 * np.sin(2 * math.pi * 50 * t)
    i = 10 * np.sin(2 * math.pi * 50 * t - math.pi / 3)          # 60 degrees lag
    pa = I.read(Results(t, {"V(a)": v, "I(b)": i}), "analyzer PA V(a) I(b)")
    s = 100 / math.sqrt(2) * 10 / math.sqrt(2)
    assert pa["S"] == pytest.approx(s, rel=1e-3)
    assert pa["pf"] == pytest.approx(0.5, rel=1e-3)
    assert pa["Q"] == pytest.approx(s * math.sqrt(3) / 2, rel=1e-3)


def test_scope_frequency_and_pp():
    r = I.read(sig(f=2000.0, amp=3.0), "scope SC V(out)")
    assert r["freq"] == pytest.approx(2000.0, rel=1e-3)
    assert r["pp"] == pytest.approx(6.0, rel=1e-3)
    assert abs(r["period"] - 5e-4) < 1e-7
    fall = I.read(sig(f=2000.0, amp=3.0), "scope SC V(out) trigger=0 slope=fall")
    assert len(fall["trigger_times"]) > 0


def test_spectrum_thd_and_dominant_harmonic():
    f0 = 100.0
    t = np.linspace(0, 10 / f0, 40000, endpoint=False)
    y = np.sin(2 * math.pi * f0 * t) + 0.1 * np.sin(2 * math.pi * 3 * f0 * t)
    sa = I.read(Results(t, {"V(x)": y}), "spectrum SA V(x) f0=100 h=10")
    assert sa["thd"] == pytest.approx(0.1, rel=1e-2)
    assert sa["dominant"] == 3
    assert sa["harmonics_pct"][3] == pytest.approx(10.0, rel=1e-2)


def test_energy_and_indicator_duty():
    t = np.linspace(0, 1.0, 10001)
    p_data = {"V(a)": np.full_like(t, 5.0), "I(R)": np.full_like(t, 2.0)}
    res = Results(t, p_data, {"element_nodes": {"R": ("a", "0")}})
    e = I.read(res, "energy EN R")
    assert e["power"] == pytest.approx(10.0, rel=1e-9)               # 5 V x 2 A
    assert e["J"] == pytest.approx(10.0, rel=1e-6)                   # over 1 s
    sq = np.where(np.sin(2 * math.pi * 10 * t) > -0.5, 1.0, 0.0)  # high for 2/3 of each period
    ind = I.read(Results(t, {"g": sq}), "indicator LED g threshold=0.5")
    assert ind["duty"] == pytest.approx(2 / 3, abs=0.01)
    assert ind["on"] in (True, False)


def test_gauge_percentage_and_logger(tmp_path):
    res = Results(np.linspace(0, 1, 1000), {"V(o)": np.full(1000, 6.0), "I(L)": np.linspace(0, 1, 1000)})
    g = I.read(res, "gauge G V(o) min=0 max=12")
    assert g["percent"] == pytest.approx(50.0, rel=1e-6)
    out = tmp_path / "log.csv"
    lg = I.read(res, f"logger LG V(o) I(L) file={out} decimate=10")
    assert lg["samples"] == 100
    rows = out.read_text().splitlines()
    assert rows[0] == "t,V(o),I(L)" and len(rows) == 101


def test_errors_are_reported_not_raised_by_read_all():
    res = sig()
    readings, warns = I.read_all(res, [["voltmeter", "VM", "V(out)"], ["nonsense", "X", "V(out)"],
                                       ["wattmeter", "W", "V(out)"], ["voltmeter", "VM2", "V(missing)"]])
    assert [r.name for r in readings] == ["VM"]
    assert len(warns) == 3
    with pytest.raises(I.MeterError):
        I.read(res, "voltmeter")
    with pytest.raises(I.MeterError):
        I.read(res, "spectrum SA V(out)")            # f0 missing


def test_netlist_meters_run_through_cli_and_server(capsys, tmp_path):
    text = """* RC with instruments
V1 in 0 DC 5
R1 in out 1k
C1 out 0 1u
.tran 10u 5m
.meter voltmeter VM V(out)
.meter energy EN R1
.meter gauge G V(out) min=0 max=5
.meter bogus X V(out)
.end
"""
    nl = pe.parse_netlist(text, title="rc")
    assert len(nl.meters) == 4
    from openpe.server import simulate_netlist
    out = simulate_netlist(text, max_points=2000)
    kinds = {m["kind"] for m in out["meters"]}
    assert {"voltmeter", "energy", "gauge"} <= kinds
    assert any("bogus" in w for w in out["warnings"])
    f = tmp_path / "rc.net"
    f.write_text(text)
    from openpe.__main__ import main
    assert main(["run", str(f)]) == 0
    printed = capsys.readouterr().out
    assert "voltmeter VM" in printed and "gauge G" in printed


def test_bundled_instrumented_buck_netlist():
    nl = pe.load_netlist(os.path.join(ROOT, "circuits", "instrumented_buck.net"))
    res = nl.run()
    readings, warns = I.read_all(res.last(2e-3), nl.meters)
    assert not warns
    names = {r.name for r in readings}
    assert {"VM", "AM", "WM", "PA", "SC", "SA", "EN", "LED", "G1", "LG"} <= names
    vm = next(r for r in readings if r.name == "VM")
    assert vm["mean"] == pytest.approx(12.0, abs=0.05)
    led = next(r for r in readings if r.name == "LED")
    assert led["duty"] == pytest.approx(0.25, abs=0.02)
    csv_path = os.path.join(ROOT, "instrumented_buck.csv")
    if os.path.exists(csv_path):
        os.remove(csv_path)


def test_plot_style_applies_to_results_plots(tmp_path):
    from openpe import plotstyle
    t = np.linspace(0, 1e-3, 500)
    res = Results(t, {"V(a)": np.sin(2 * math.pi * 2e3 * t), "I(R)": np.cos(2 * math.pi * 2e3 * t)})
    fig = res.plot("V(a)", ["I(R)"], save=str(tmp_path / "w.png"))
    ax = fig.axes[0]
    assert not ax.spines["top"].get_visible() and not ax.spines["right"].get_visible()
    assert ax.get_lines()[0].get_color() == plotstyle.CURVES[0]
    assert fig.get_facecolor()[:3] == (1.0, 1.0, 1.0)
    plotstyle.set_default("dark")
    try:
        fig2 = res.plot("V(a)", save=str(tmp_path / "d.png"))
        assert fig2.get_facecolor()[:3] != (1.0, 1.0, 1.0)
    finally:
        plotstyle.set_default("light")
    assert (tmp_path / "w.png").stat().st_size > 2000
    assert res.plot_spectrum("V(a)", 2e3, cycles=2, save=str(tmp_path / "s.png")) is not None
