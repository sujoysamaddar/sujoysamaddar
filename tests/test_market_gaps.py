"""Gap-closing features: SPICE compatibility, steady-state, EMI, induction motor + FOC, device library, C codegen."""
import math
import shutil
import subprocess

import numpy as np
import pytest

import openpe as pe
from openpe import codegen, devicelib, drives, emi
from openpe.machines import InductionMotor, induction_motor_params
from openpe.netlist import parse
from openpe.steady import steady_state
from openpe.waveforms import Exp, Pulse


# ---------------------------------------------------------------- SPICE compatibility
def test_pulse_and_exp_waveforms():
    p = Pulse(0, 5, td=1e-3, tr=1e-4, tf=1e-4, pw=4e-4, per=1e-3)
    assert p(0) == 0 and p(1e-3 + 1e-4 + 1e-4) == 5 and p(1e-3 + 5e-5) == pytest.approx(2.5)
    assert p(1e-3 + 1e-4 + 4e-4 + 5e-5) == pytest.approx(2.5) and p(2e-3 + 2e-4) == 5     # periodic
    with pytest.raises(ValueError):
        Pulse(0, 1, 0, 1e-3, 1e-3, 1e-3, 2e-3)
    e = Exp(0, 1, td1=0, tau1=1e-3, td2=5e-3, tau2=1e-3)
    assert e(4e-3) == pytest.approx(1 - math.exp(-4), rel=1e-6) and e(1.0) < 0.05


def test_netlist_pulse_model_and_step():
    nl = parse("""
.param R1=100
.model DMOD D(Is=1e-12 N=1.5 Cjo=1p)
V1 in 0 PULSE(0 10 0 1u 1u 0.4m 1m)
R1 in a {R1}
D1 a 0 DMOD
.step param R1 list 100 1k
.tran 2u 2m
""")
    d = next(e for e in nl.circuit.elements if e.name == "D1")
    assert d.is_ == 1e-12 and d.n == 1.5
    runs = nl.run_steps()
    assert list(runs) == [100.0, 1000.0]
    assert runs[100.0]["V(a)"].max() > runs[1000.0]["V(a)"].max()           # more current -> higher diode drop
    assert np.isclose(runs[100.0]["V(in)"].max(), 10, atol=1e-6)


def test_netlist_pwl_meas_include_and_mos_model(tmp_path):
    (tmp_path / "parts.lib").write_text(".model MYN NMOS(VTO=2 KP=0.1)\n.model QN NPN(BF=150 IS=1e-15)\n")
    nl = parse("""
.include parts.lib
V1 in 0 PWL(0 0 1m 5 2m 5)
R1 in out 1k
M1 out in 0 0 MYN
Q1 out in 0 QN
.meas avg V(out)
.tran 10u 2m
""", base_dir=str(tmp_path))
    m = next(e for e in nl.circuit.elements if e.name == "M1")
    assert m.vth == 2.0 and nl.measures
    assert nl.run()["V(in)"][-1] == pytest.approx(5.0)
    with pytest.raises(ValueError):
        parse(".include missing.lib\nR1 a 0 1k\n")


def test_step_sweep_product_and_errors():
    nl = parse(".param A=1 B=1\nV1 a 0 {A}\nR1 a b {B}\nR2 b 0 1k\n.step param A list 1 2\n.step param B list 1k 3k\n.tran 1u 10u\n")
    assert len(nl.run_steps()) == 4
    with pytest.raises(ValueError):
        parse(".step oct dec 3\nR1 a 0 1\n")


# ---------------------------------------------------------------- steady state
def _buck(duty=0.25):
    c = pe.Circuit("buck")
    c.V("Vin", "in", "0", 48)
    c.S("Q1", "in", "sw", "gate")
    c.D("D1", "0", "sw")
    c.L("L1", "sw", "out", 100e-6)
    c.C("C1", "out", "0", 220e-6)
    c.R("Rl", "out", "0", 6.0)
    c.add(pe.Constant("duty", duty), pe.PWM("gate", "duty", freq=50e3))
    return c


def test_steady_state_matches_long_transient():
    ss = steady_state(_buck(), 20e-6, 0.1e-6)
    assert ss.converged and ss.mode == "shooting" and ss.iterations < 15
    assert ss.state["C1"] == pytest.approx(12.0, abs=0.1) and ss.state["L1"] == pytest.approx(2.0, abs=0.05)
    long = _buck().simulate(0.1e-6, 12e-3)
    assert ss.results["V(out)"].mean() == pytest.approx(long.last(20e-6)["V(out)"].mean(), abs=0.02)
    with pytest.raises(ValueError):
        steady_state(_buck(), 20e-6, 15e-6)


def test_steady_state_settle_mode_for_closed_loop():
    c = pe.Circuit("buck pi")
    c.V("Vin", "in", "0", 48)
    c.S("Q1", "in", "sw", "gate")
    c.D("D1", "0", "sw")
    c.L("L1", "sw", "out", 100e-6)
    c.C("C1", "out", "0", 220e-6)
    c.R("Rl", "out", "0", 6.0)
    c.add(pe.VoltageSensor("vo", "out"), pe.Constant("vr", 12.0), pe.Sum("e", ["vr", "vo"], "+-"),
          pe.PI("duty", "e", kp=0.02, ki=100, lo=0, hi=0.9), pe.PWM("gate", "duty", freq=50e3))
    ss = steady_state(c, 20e-6, 0.1e-6, settle_periods=3)
    assert ss.mode == "settle" and len(ss.history) == 3


# ---------------------------------------------------------------- EMI
def test_emi_limits_spectrum_and_filter():
    f = np.array([100e3, 150e3, 300e3, 500e3, 2e6, 6e6, 40e6])
    lim = emi.limit_dbuv(f, cls="B", detector="qp")
    assert np.isnan(lim[0]) and lim[1] == pytest.approx(66) and lim[3] == pytest.approx(56)
    assert lim[4] == 56 and lim[5] == 60 and np.isnan(lim[6])
    assert emi.limit_dbuv(300e3, cls="A")[()] == 79
    t = np.arange(0, 1e-3, 1e-7)
    v = 0.01 * np.sin(2 * math.pi * 1e6 * t)                       # 10 mV peak -> 7.07 mV rms = 77 dBuV
    fs, db = emi.spectrum_dbuv(t, v)
    assert fs[np.argmax(db)] == pytest.approx(1e6, rel=0.01) and db.max() == pytest.approx(77, abs=1.0)
    rep = emi.check(fs, db, cls="B")
    assert not rep.passed and rep.worst_margin_db < -15
    assert emi.check(fs, db - 40, cls="B").passed
    L, C = emi.lc_filter(100e3, 40, z0=2.0)
    fc = 1 / (2 * math.pi * math.sqrt(L * C))
    assert fc == pytest.approx(100e3 / 10, rel=1e-6)


def test_emi_lisn_in_simulation():
    c = pe.Circuit("emi")
    c.V("Vs", "vsrc", "0", 48)
    node = emi.add_lisn(c, "vsrc", "in")
    c.C("Cin", "in", "0", 10e-6)
    c.S("Q1", "in", "sw", "g", ron=20e-3)
    c.D("D1", "0", "sw")
    c.L("L1", "sw", "out", 100e-6)
    c.C("C1", "out", "0", 220e-6)
    c.R("Rl", "out", "0", 6.0)
    c.add(pe.Constant("d", 0.25), pe.PWM("g", "d", 100e3))
    r = c.simulate(10e-9, 0.6e-3)
    w = r.last(0.2e-3)
    f, db = emi.spectrum_dbuv(w.t, w[f"V({node})"])
    rep = emi.check(f, db, cls="B")
    assert rep.f is not None and np.isfinite(rep.worst_margin_db)


# ---------------------------------------------------------------- induction motor, PMSM FOC
def test_induction_motor_direct_on_line_start():
    pr = induction_motor_params(7.5e3)
    c = pe.Circuit("im")
    c.add(pe.ThreePhaseSource("Vs", "a", "b", "c", "0", 400, 50))
    c.add(InductionMotor("M1", "a", "b", "c", "n", t_load=lambda t, w: 20.0, **pr))
    c.R("Rn", "n", "0", 1e6)
    r = c.simulate(100e-6, 1.6)
    rpm = r["rpm(M1)"][-1]
    assert 1450 < rpm < 1500 and 0.0 < r["slip(M1)"][-1] < 0.04
    assert r["Te(M1)"][-300:].mean() == pytest.approx(20.0, rel=0.02)
    assert r["Te(M1)"].max() > 2 * 20.0                       # starting torque peak


def test_induction_motor_netlist_letter():
    nl = parse("Vs a 0 0\nU1 a b c n rs=0.5 rr=0.4 lls=2m llr=2m lm=60m p=2 j=0.05 tl=3\nR1 n 0 1meg\n.tran 100u 1m\n")
    assert any(type(e).__name__ == "InductionMotor" for e in nl.circuit.elements)


def test_pm_machine_torque_at_standstill():
    c = pe.Circuit("pm")
    c.add(pe.ThreePhaseSource("Vs", "a", "b", "c", "0", 20, 50))
    c.add(pe.SynchronousGenerator("M", "a", "b", "c", "n", pole_pairs=2, psi=0.2, xs=1.0, ra=0.2, j=0.01, w0=0.0))
    c.R("Rn", "n", "0", 1e6)
    r = c.simulate(50e-6, 0.02)
    assert np.abs(r["Te(M)"]).max() > 0.1                      # torque exists with the rotor stopped


def test_pmsm_foc_tracks_speed_and_holds_id_zero():
    c = drives.pmsm_foc(speed_ref=100.0, ramp_time=0.02, load=3.0, bw_speed=120.0)
    r = c.simulate(0.5e-6, 0.12, record_every=20)
    w = r.last(0.01)
    assert w["speed(M1)"].mean() == pytest.approx(100.0, rel=0.08)
    assert abs(w["Id"].mean()) < 1.0
    assert -w["Te(M1)"].mean() == pytest.approx(3.0 + 1e-3 * 100.0, abs=0.8)       # generator convention: motoring Te < 0


def test_park_blocks_roundtrip():
    c = pe.Circuit("park")
    c.add(pe.SineWave("a", 10, 50, 0), pe.SineWave("b", 10, 50, -120), pe.SineWave("c", 10, 50, 120),
          pe.SineWave("th", 1.0, 0.0), pe.Ramp("ang", slope=2 * math.pi * 50))
    c.add(pe.ABCtoDQ("d", "q", "a", "b", "c", "ang", offset=0.0), pe.DQtoABC("a2", "b2", "c2", "d", "q", "ang"))
    c.R("R", "x", "0", 1.0)
    c.V("V", "x", "0", 0.0)
    r = c.simulate(10e-6, 0.02)
    k = len(r.t) // 2
    # sin(wt) phase-a with cos-referenced Park: d = 0, q = -amplitude, and the round trip reproduces the phases
    assert abs(r["d"][k:]).max() < 0.2 and r["q"][k:].mean() == pytest.approx(-10.0, abs=0.3)
    assert np.allclose(r["a2"][k:], r["a"][k:], atol=0.2)


# ---------------------------------------------------------------- device library
def test_device_library_losses_scale_with_current_and_voltage():
    d = devicelib.get("SiC-1200V-40m")
    assert d.v_on(10, 25) == pytest.approx(0.4) and d.v_on(10, 125) > d.v_on(10, 25)
    assert d.e_on(20, 800, 150) > d.e_on(10, 800, 150)
    assert d.e_on(20, 400, 150) < d.e_on(20, 800, 150)
    assert float(d.e_on(100, 800, 150)) > float(d.e_on(60, 800, 150))      # extrapolates past the table
    assert d.rth_jc == pytest.approx(0.36) and d.zth_at(10) == pytest.approx(0.36, rel=0.01)
    assert devicelib.recommend(400, 30)[0].vmax >= 600
    with pytest.raises(KeyError):
        devicelib.get("nope")


def test_device_analysis_on_a_buck_leg():
    c = pe.Circuit("loss")
    c.V("Vin", "in", "0", 400)
    c.S("Q1", "in", "sw", "g", ron=40e-3)
    c.D("D1", "0", "sw", vf=0.5)
    c.L("L1", "sw", "out", 200e-6, ic=20.0)
    c.C("C1", "out", "0", 100e-6, ic=160.0)
    c.R("Rl", "out", "0", 8.0)
    c.add(pe.Constant("d", 0.4), pe.PWM("g", "d", 100e3))
    r = c.simulate(50e-9, 0.8e-3)
    w = r.last(0.1e-3)
    rep = devicelib.analyse(w, "Q1", devicelib.get("SiC-1200V-40m"), vdc=400, ta=60, rth_sink=0.3)
    assert rep.events_on == pytest.approx(10, abs=1) and rep.f_sw_est == pytest.approx(100e3, rel=0.15)
    assert rep.p_sw > 5 and rep.p_cond > 5 and rep.tj_mean > 60 and rep.margin_k > 0
    hot = devicelib.analyse(w, "Q1", devicelib.get("SiC-1200V-40m"), vdc=400, ta=60, rth_sink=2.0)
    assert hot.tj_mean > rep.tj_mean and hot.p_cond > rep.p_cond                  # electro-thermal feedback
    rows = devicelib.sweep_current(devicelib.get("IGBT-1200V-50A"), 600, 10e3)
    assert rows[-1][1] > rows[0][1]


# ---------------------------------------------------------------- C code generation
def _controller():
    c = pe.Circuit("ctl")
    c.add(pe.VoltageSensor("vo", "out"), pe.Constant("vref", 12.0), pe.Sum("e", ["vref", "vo"], "+-"),
          pe.PI("duty", "e", kp=0.05, ki=200, lo=0, hi=0.9), pe.LowPass("vf", "vo", 1000),
          pe.Gain("g2", "vf", 0.01), pe.PWM("gate", "duty", freq=50e3))
    return c


def test_codegen_text_and_errors():
    cs, hs = codegen.generate_c(_controller(), dt=20e-6, name="buckctl")
    assert "void buckctl_step(" in cs and "float vo;" in hs and "float duty;" in hs
    bad = pe.Circuit("bad")
    bad.add(pe.VoltageSensor("v", "a"), pe.SampleHold("x", "v", fs=1e3))
    with pytest.raises(NotImplementedError):
        codegen.generate_c(bad, dt=1e-5)


@pytest.mark.skipif(shutil.which("gcc") is None, reason="needs a C compiler")
def test_codegen_matches_python_blocks(tmp_path):
    c = _controller()
    dt = 20e-6
    codegen.write(str(tmp_path), c, dt, name="ctl", real="double")
    (tmp_path / "main.c").write_text('#include <stdio.h>\n#include "ctl.h"\nint main(){ctl_t s;ctl_in_t in;ctl_out_t o;ctl_init(&s);'
                                     'for(int k=0;k<300;k++){in.vo=8+0.015*k;ctl_step(&s,&in,&o);printf("%.15f\\n",o.duty);}return 0;}')
    subprocess.run(["gcc", "-O1", "main.c", "ctl.c", "-lm", "-o", "a.out"], cwd=tmp_path, check=True)
    got = np.array(subprocess.run(["./a.out"], cwd=tmp_path, capture_output=True, text=True, check=True).stdout.split(), float)

    class Ctx:
        pass
    ctx = Ctx()
    ctx.dt, ctx.t = dt, 0.0
    blk = {b.outputs[0]: b for b in c.blocks}
    for b in c.blocks:
        b.init(ctx)
    ref = []
    for k in range(300):
        e = blk["e"].step([12.0, 8 + 0.015 * k], ctx)
        ref.append(blk["duty"].step([e], ctx))
    assert np.max(np.abs(got - np.array(ref))) < 1e-12


@pytest.mark.skipif(shutil.which("gcc") is None, reason="needs a C compiler")
def test_codegen_compiles_foc_controller(tmp_path):
    foc = drives.pmsm_foc()
    ctl = pe.Circuit("foc ctl")
    ctl.blocks = [b for b in foc.blocks if not isinstance(b, pe.PWM)]
    codegen.write(str(tmp_path), ctl, 100e-6, name="foc", outputs=["da", "db", "dc"])
    r = subprocess.run(["gcc", "-c", "-Wall", "foc.c", "-o", "foc.o"], cwd=tmp_path, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr


# ---------------------------------------------------------------- second round: DCM, tolerance, grid-tie, reliability, report
from openpe import gridtie, reliability, report
from openpe import tolerance as tol
from openpe.smallsignal import dcm_model


def _dcm_circuit(top, vin, duty, L, C, R, f):
    c = pe.Circuit(top)
    c.V("Vin", "in", "0", vin)
    c.add(pe.Constant("d", duty), pe.PWM("g", "d", f))
    if top == "buck":
        c.S("Q", "in", "sw", "g")
        c.D("D", "0", "sw")
        c.L("L", "sw", "out", L)
    else:
        c.L("L", "in", "sw", L)
        c.S("Q", "sw", "0", "g")
        c.D("D", "sw", "out")
    c.C("C", "out", "0", C)
    c.R("R", "out", "0", R)
    return c


@pytest.mark.parametrize("top,vin,vout,L", [("buck", 48, 12, 10e-6), ("boost", 12, 24, 4e-6)])
def test_dcm_model_matches_simulation(top, vin, vout, L):
    m = dcm_model(top, vin, vout, L, 100e-6, 10.0, 100e3)
    assert m.k < m.k_crit and m.gvd.dc_gain > 0 and m.pole_hz > 100
    r = _dcm_circuit(top, vin, m.duty, L, 100e-6, 10.0, 100e3).simulate(20e-9, 8e-3, record_every=10)
    assert r.last(0.3e-3)["V(out)"].mean() == pytest.approx(vout, rel=0.02)
    assert r.last(0.3e-3)["I(L)"].min() < 0.05 * r.last(0.3e-3)["I(L)"].max()        # really discontinuous


def test_dcm_model_rejects_ccm_and_bad_input():
    with pytest.raises(ValueError):
        dcm_model("buck", 48, 12, 1e-3, 100e-6, 10.0, 100e3)
    with pytest.raises(ValueError):
        dcm_model("boost", 24, 12, 4e-6, 100e-6, 10.0, 100e3)
    with pytest.raises(ValueError):
        dcm_model("sepic", 12, 12, 4e-6, 100e-6, 10.0, 100e3)


def _divider():
    c = pe.Circuit("div")
    c.V("V1", "in", "0", 10)
    c.R("R1", "in", "out", 1e3)
    c.R("R2", "out", "0", 1e3)
    c.C("C1", "out", "0", 1e-6)
    return c


SIM = dict(dt=10e-6, t_end=10e-3)


def test_monte_carlo_sensitivity_worst_case():
    metric = lambda r: r["V(out)"][-1]
    spec = {"R1": 0.05, "R2": 0.05}
    mc = tol.monte_carlo(_divider(), spec, metric, SIM, n=80, seed=3, limits=(4.7, 5.3))
    assert mc.nominal == pytest.approx(5.0, abs=1e-3) and 0.005 < mc.values.std() < 0.08
    assert mc.values.min() >= 4.75 - 1e-6 and mc.values.max() <= 5.25 + 1e-6 and mc.yield_fraction == 1.0
    again = tol.monte_carlo(_divider(), spec, metric, SIM, n=80, seed=3)
    assert np.allclose(again.values, mc.values)                                   # reproducible
    par = tol.monte_carlo(_divider(), spec, metric, SIM, n=80, seed=3, workers=2)
    assert np.allclose(par.values, mc.values)
    se = tol.sensitivity(_divider(), {"R1": 0.05, "R2": 0.05, "V1": 0.01}, metric, SIM)
    s = {r[0]: r[3] for r in se.rows}
    assert s["V1"] == pytest.approx(1.0, abs=0.02) and s["R1"] == pytest.approx(-0.5, abs=0.03) and s["R2"] == pytest.approx(0.5, abs=0.03)
    wc = tol.worst_case(_divider(), spec, metric, SIM)
    assert wc.high == pytest.approx(5.25, abs=0.01) and wc.low == pytest.approx(4.75, abs=0.01)
    matched = tol.monte_carlo(_divider(), spec, metric, SIM, n=30, seed=1, groups=[("R1", "R2")])
    assert matched.values.std() < 1e-3                                            # matched resistors: ratio unchanged
    with pytest.raises(ValueError):
        tol.monte_carlo(_divider(), {"R1": ("triangle", 0.1)}, metric, SIM, n=2)


def test_monte_carlo_attribute_and_uniform():
    c = _divider()
    mc = tol.monte_carlo(c, {"V1": ("uniform", 0.1)}, lambda r: r["V(out)"][-1], SIM, n=40, seed=2)
    assert 4.5 - 1e-6 <= mc.values.min() and mc.values.max() <= 5.5 + 1e-6 and mc.values.std() > 0.1


def test_grid_tied_inverter_power_and_quality():
    c = gridtie.single_phase_inverter(p_ref=2000.0, q_ref=500.0)
    r = c.simulate(0.4e-6, 0.1, record_every=5)
    w = r.last(0.04)
    p, q = gridtie.injected_power(w)
    assert p == pytest.approx(2000.0, rel=0.03) and q == pytest.approx(500.0, abs=60)
    assert w.thd("I(Lf)", 50.0, cycles=2) < 0.03


def test_reliability_models():
    # 10 degree rule
    assert reliability.capacitor_life(5000, 105, 85) == pytest.approx(20000)
    assert reliability.capacitor_life(5000, 105, 55) == pytest.approx(5000 * 2 ** 5)
    hot = reliability.capacitor_life(5000, 105, 85, i_ripple=3.0, esr=0.1, rth=10.0)
    assert hot < reliability.capacitor_life(5000, 105, 85)
    assert reliability.capacitor_life(5000, 105, 85, v_ratio=0.8) > reliability.capacitor_life(5000, 105, 85)
    # power cycling: larger swing, shorter life
    a = reliability.power_cycling_life(40, 90, 1.0, 10)
    b = reliability.power_cycling_life(80, 90, 1.0, 10)
    assert a > 10 * b > 0 and 1e4 < b < 1e9
    assert reliability.power_cycling_life(0, 90, 1, 10) == float("inf")
    dmg, years = reliability.mission_damage(dict(i_bond=10), [(1e5, 40, 90, 1.0), (1e4, 80, 110, 1.0)])
    assert dmg > 0 and years == pytest.approx(1 / dmg)
    mt, fit, rows = reliability.mtbf([("C1", 10), ("Q1", 20, 100)])
    assert fit > 30 and rows[0][0] == "Q1" and mt == pytest.approx(1e9 / fit)


def test_html_report(tmp_path):
    c = _divider()
    res = c.simulate(**SIM)
    r = report.circuit_report(c, res, signals=["V(out)"], measures={"Vout (mean)": ("V(out)", "mean")}, window=2e-3)
    r.text("Hello <world>").table([["a", 1]], header=["k", "v"])
    path = r.save(str(tmp_path / "r.html"))
    txt = open(path, encoding="utf-8").read()
    assert "data:image/png;base64," in txt and "Vout (mean)" in txt and "&lt;world&gt;" in txt and "R1" in txt


# ---------------------------------------------------------------- third round: validation, noise, contingency, PV curve
from openpe import validation
from openpe.power import PowerSystem, contingency, pv_curve


def test_validation_suite_all_within_tolerance():
    rows = validation.run()
    bad = [validation.format_row(c) for c in rows if not c.passed]
    assert not bad, "\n".join(bad)
    assert len(rows) >= 15


def test_validation_reports_failures_not_exceptions(monkeypatch):
    def boom():
        raise RuntimeError("x")
    monkeypatch.setattr(validation, "CASES", (boom,))
    rows = validation.run()
    assert not rows[0].passed and "ERROR" in rows[0].note and "0/1" in validation.report(rows)


def test_noise_analysis_kt_over_c_and_dominant_source():
    c = pe.Circuit("n")
    c.V("V1", "in", "0", 0.0, ac=1.0)
    c.R("R1", "in", "out", 10e3)
    c.C("C1", "out", "0", 1e-9)
    n = c.noise("out", np.logspace(1, 8, 400), source="V1", temp=27.0)
    kt = 1.380649e-23 * 300.15
    assert n.onoise[0] == pytest.approx(math.sqrt(4 * kt * 10e3), rel=1e-4)
    assert n.rms() == pytest.approx(math.sqrt(kt / 1e-9), rel=0.01)            # the kT/C result, independent of R
    assert n.dominant(100.0) == "R1" and n.inoise[0] == pytest.approx(math.sqrt(4 * kt * 10e3), rel=1e-3)
    with pytest.raises(ValueError):
        n2 = c.noise("out", [100.0])
        n2.inoise


def test_noise_netlist_directive_and_shot_noise():
    nl = parse("V1 in 0 5 ac 1\nR1 in a 1k\nD1 a 0 is=1e-14 n=1\n.noise V(a) dec 5 10 100k source=V1\n")
    r = nl.noise()
    assert r.freq[0] == 10 and r.onoise[0] > 0 and "D1" in r.contrib and "R1" in r.contrib


def _grid():
    ps = PowerSystem("t", 100.0, 60.0)
    ps.add_bus("S", 110, "slack")
    ps.add_bus("A", 110)
    ps.add_bus("B", 110)
    ps.add_utility("U", "S", 5000)
    ps.add_line("L1", "S", "A", 0.01, 0.06, rating_mva=200)
    ps.add_line("L2", "S", "A", 0.01, 0.06, rating_mva=200)
    ps.add_line("L3", "A", "B", 0.02, 0.08, rating_mva=200)
    ps.add_load("LD", "B", 30, pf=0.95)
    return ps


def test_contingency_flags_radial_and_overload():
    rep = contingency(_grid())
    assert rep.base_ok
    names = {(o.kind, o.name): o for o in rep.outages}
    assert not names[("branch", "L3")].converged                                   # B islanded
    assert names[("branch", "L1")].secure and names[("branch", "L2")].secure         # parallel lines carry it
    weak = _grid()
    weak.branches["L1"].rating_mva = 40.0
    weak.branches["L2"].rating_mva = 40.0
    rep2 = contingency(weak, load_limit=60.0)
    assert any(o.overloads for o in rep2.outages if o.name in ("L1", "L2"))
    assert "NO SOLUTION" in rep.to_text() and rep.worst(1)[0].name == "L3"


def test_pv_curve_collapse_and_margin():
    ps = _grid()
    pv = pv_curve(ps, step=0.5)
    assert pv.max_loading > 3.0 and pv.margin_pct == pytest.approx(100 * (pv.max_loading - 1))
    assert pv.critical_bus == "B" and pv.v["B"][-1] < pv.v["B"][0]
    # a stiffer source gives more margin
    stiff = _grid()
    stiff.utilities["U"].mva_sc = 50000
    assert pv_curve(stiff, step=0.5).max_loading > pv.max_loading
    bad = _grid()
    bad.loads["LD"].p_mw = 1e5
    with pytest.raises(Exception):
        pv_curve(bad)


# ---------------------------------------------------------------- adaptive stepping / event location
def _buck_pwm(duty, L=100e-6, R=6.0):
    c = pe.Circuit("b")
    c.V("Vin", "in", "0", 48)
    c.S("Q", "in", "sw", "g")
    c.D("D", "0", "sw")
    c.L("L", "sw", "out", L)
    c.C("C", "out", "0", 100e-6)
    c.R("R", "out", "0", R)
    c.add(pe.Constant("d", duty), pe.PWM("g", "d", 100e3))
    return c


def test_adaptive_pwm_edges_remove_duty_quantisation():
    ref = _buck_pwm(0.2537).simulate(25e-9, 12e-3, record_every=40).last(0.5e-3)["V(out)"].mean()
    for dt in (2e-6, 0.5e-6):                      # 5 and 20 steps per switching period
        a = _buck_pwm(0.2537).simulate(dt, 12e-3, adaptive=True, record_every=max(1, int(1e-6 / dt)))
        assert a.last(0.5e-3)["V(out)"].mean() == pytest.approx(ref, abs=0.1)
        assert a.meta["stats"]["pwm_edges"] > 1000
    plain = _buck_pwm(0.2537).simulate(2e-6, 12e-3).last(0.5e-3)["V(out)"].mean()
    assert abs(plain - ref) > 0.5                  # the fixed grid cannot resolve this duty at all


def test_adaptive_locates_diode_commutation_in_dcm():
    ref = _buck_pwm(0.13, L=10e-6, R=10.0).simulate(10e-9, 5e-3, record_every=100).last(0.3e-3)["V(out)"].mean()
    r = _buck_pwm(0.13, L=10e-6, R=10.0).simulate(0.5e-6, 5e-3, adaptive=True, record_every=2)
    assert r.meta["stats"]["events_located"] > 400
    assert r.last(0.3e-3)["V(out)"].mean() == pytest.approx(ref, rel=0.02)
    assert r.last(0.3e-3)["I(L)"].min() >= -1e-3                 # current stops at zero, no negative undershoot


def test_adaptive_is_off_by_default_and_in_netlist():
    r = _buck_pwm(0.25).simulate(1e-6, 1e-4)
    assert r.meta["stats"]["pwm_edges"] == 0 and r.meta["stats"]["events_located"] == 0
    nl = parse("V1 a 0 1\nR1 a 0 1\n.tran 1u 10u adaptive=1\n")
    assert nl.tran["adaptive"] is True


def test_pwm_carrier_edges_match_gate():
    b = pe.PWM("g", "d", 1e3)
    for u in (0.1, 0.5, 0.93):
        edges = b.carrier_edges(0.0, 3e-3, u)
        assert len(edges) == 6
        for te in edges:
            assert b.gate_at(te - 1e-9, u) != b.gate_at(te + 1e-9, u)
    assert b.carrier_edges(0, 1e-3, 0.0) == [] and b.carrier_edges(0, 1e-3, 1.0) == []
    saw = pe.PWM("g", "d", 1e3, carrier="sawtooth")
    assert len(saw.carrier_edges(0, 2e-3, 0.4)) == 2


# ---------------------------------------------------------------- peak current mode
from openpe.smallsignal import peak_current_model


def _pcm_circuit(top, vin, vc, se, R, vc_step=None):
    c = pe.Circuit("pcm")
    c.V("Vin", "in", "0", vin)
    if top == "buck":
        c.S("Q", "in", "sw", "g")
        c.D("D", "0", "sw")
        c.L("L", "sw", "out", 47e-6)
    else:
        c.L("L", "in", "sw", 47e-6)
        c.S("Q", "sw", "0", "g")
        c.D("D", "sw", "out")
    c.add(pe.CurrentSensor("il", "L"))
    c.C("C", "out", "0", 100e-6)
    c.R("R", "out", "0", R)
    c.add(pe.Constant("vc", vc), pe.PeakCurrentMode("g", "il", "vc", fclk=100e3, ri=0.5, se=se))
    if vc_step:
        c.at(*vc_step)
    return c


@pytest.mark.parametrize("top,vin,vcs,se,R,tol", [("buck", 24, (1.2, 1.4), 2e4, 5.0, 0.01), ("boost", 12, (2.0, 2.2), 4e4, 20.0, 0.03)])
def test_peak_current_dc_gain_matches_simulation(top, vin, vcs, se, R, tol):
    vo = [_pcm_circuit(top, vin, vc, se, R).simulate(20e-9, 3.5e-3, record_every=50).last(0.2e-3)["V(out)"].mean() for vc in vcs]
    m = peak_current_model(top, vin, 0.5 * (vo[0] + vo[1]), 47e-6, 100e-6, R, 100e3, 0.5, se=se)
    assert m.dc_gain == pytest.approx((vo[1] - vo[0]) / (vcs[1] - vcs[0]), rel=tol)
    assert (m.rhp_zero_hz is not None) == (top == "boost") and m.subharmonic_stable


def test_peak_current_pole_matches_step_response():
    c = _pcm_circuit("buck", 24, 1.2, 2e4, 5.0, vc_step=(2.5e-3, "vc", 1.4))
    r = c.simulate(20e-9, 5.5e-3, record_every=25)
    t, v = r.t, r["V(out)"]
    v0, v1 = v[(t > 2.3e-3) & (t < 2.5e-3)].mean(), v[t > 5.2e-3].mean()
    k = int(np.argmax((t > 2.5e-3) & (v >= v0 + 0.632 * (v1 - v0))))
    m = peak_current_model("buck", 24, 0.5 * (v0 + v1), 47e-6, 100e-6, 5.0, 100e3, 0.5, se=2e4)
    assert t[k] - 2.5e-3 == pytest.approx(1 / (2 * math.pi * m.pole_hz), rel=0.05)


def test_peak_current_subharmonic_and_errors():
    no_ramp = peak_current_model("buck", 24, 15.0, 47e-6, 100e-6, 5.0, 100e3, 0.5)          # D = 0.62 > 0.5
    assert not no_ramp.subharmonic_stable and math.isinf(no_ramp.qp) and "SUBHARMONIC" in no_ramp.to_text()
    ramped = peak_current_model("buck", 24, 15.0, 47e-6, 100e-6, 5.0, 100e3, 0.5, se=4e4)
    more = peak_current_model("buck", 24, 15.0, 47e-6, 100e-6, 5.0, 100e3, 0.5, se=2e5)
    assert ramped.subharmonic_stable and more.qp < ramped.qp < 20       # more ramp, lower Q
    esr = peak_current_model("buck", 24, 8.0, 47e-6, 100e-6, 5.0, 100e3, 0.5, se=2e4, rc=0.05)
    assert len(esr.gvc.num) == 2
    with pytest.raises(ValueError):
        peak_current_model("sepic", 24, 8.0, 47e-6, 100e-6, 5.0, 100e3, 0.5)
    with pytest.raises(ValueError):
        pe.PeakCurrentMode("g", "il", "vc", fclk=0.0)
    nl = parse("V1 in 0 24\nR1 in 0 1\nB1 PCM g il vc fclk=100k ri=0.5 se=2e4\n.tran 1u 2u\n")
    assert any(type(b).__name__ == "PeakCurrentMode" for b in nl.circuit.blocks)


# ---------------------------------------------------------------- behavioural sources, .func, expressions, .lib sections
from openpe.behavioral import Expression


def test_expression_parser_is_restricted_and_supports_spice_syntax():
    e = Expression("2k*V(a,b)^2 + limit(V(c), -1, 1) + if(V(a)>1, 5, 7)")
    assert set(e.nodes) == {"a", "b", "c"}
    v = {"a": 3.0, "b": 1.0, "c": 5.0}
    assert e.evaluate(lambda n: v[n], lambda n: 0.0, 0.0) == pytest.approx(2000 * 4 + 1 + 5)
    for bad in ("__import__('os').system('x')", "V(a).real", "[1,2]", "lambda: 1", "open('f')", "x.y"):
        with pytest.raises(ValueError):
            Expression(bad)
    with pytest.raises(ValueError):
        Expression("1 +")
    with pytest.raises(ValueError):
        Expression("unknown_name + 1")


def test_behavioral_sources_on_netlist_lines():
    nl = parse("""
.param gain=3 k={gain*2}
.func sq(x) {x*x}
V1 in 0 SIN(0 1 1k)
B1 out 0 V=k*V(in)+0.1*sq(V(in))
Rl out 0 1k
B2 cur 0 I=limit(V(in)/1k, -0.4m, 0.4m)
R2 cur 0 1k
E3 y 0 value={2*V(in)+time*0}
G4 z 0 value={V(in)*1m}
R3 z 0 1k
.tran 2u 2m
""")
    r = nl.run()
    assert np.max(np.abs(r["V(out)"] - (6 * r["V(in)"] + 0.1 * r["V(in)"] ** 2))) < 1e-6
    assert r["V(cur)"].max() == pytest.approx(0.4, abs=1e-3)                    # limited at 0.4 mA * 1k
    assert r["V(y)"].max() == pytest.approx(2.0, abs=1e-6) and r["V(z)"].min() == pytest.approx(-1.0, abs=1e-6)
    assert r["I(B1)"][100] == pytest.approx(-r["V(out)"][100] / 1e3, rel=1e-3)


def test_behavioral_source_uses_branch_current_and_time():
    nl = parse("V1 a 0 1\nR1 a b 1k\nVs b 0 0\nB1 c 0 V=I(Vs)*2k+time\nR2 c 0 1k\n.tran 10u 1m\n")
    r = nl.run()
    # I(Vs) = 1 mA flows a -> b -> Vs (positive into its + terminal): V(c) = 1 mA * 2k + time
    assert r["V(c)"][-1] == pytest.approx(2.0 + r.t[-1], abs=0.02)
    with pytest.raises(ValueError):
        parse("B1 a 0 V=V(nowhere)\nR1 a 0 1\n.tran 1u 2u\n").run()


def test_vendor_style_library_sections_models_and_params(tmp_path):
    (tmp_path / "parts.lib").write_text(
        "* original test library (no vendor content)\n"
        ".lib DIODES\n.model DX D(Is=2e-12 N=1.8 Rs=0.3 Cjo=5p M=0.5 Vj=0.7 Tt=2n Level=1)\n.endl DIODES\n"
        ".lib FILTERS\n.subckt RCF in out PARAMS: r=1k c=1u\nR1 in out {r}\nC1 out 0 {c}\n.ends RCF\n.endl FILTERS\n")
    nl = parse(".lib parts.lib DIODES\n.lib parts.lib FILTERS\n.options reltol=1e-4\n.temp 40\n"
               "V1 in 0 5\nR1 in a 1k\nD1 a 0 DX\nX1 in f RCF r=2k c=0.5u\n.tran 10u 1m\n", base_dir=str(tmp_path))
    d = next(e for e in nl.circuit.elements if e.name == "D1")
    assert d.is_ == pytest.approx(2e-12 * 2.89, rel=0.02) and d.n == 1.8 and d.rs == 0.3     # .temp 40: saturation current scaled from its 27 C value
    assert any(".options" in w for w in nl.warnings) and not any(".temp" in w for w in nl.warnings)       # .options is ignored with a warning, .temp is applied
    r = nl.run()
    assert 0.5 < r["V(a)"][-1] < 1.2 and r["V(f)"][-1] == pytest.approx(5 * (1 - math.exp(-1)), rel=0.01)       # RC = 2k * 0.5u = 1 ms


def test_unsupported_model_type_is_a_warning_not_a_failure():
    nl = parse(".model JX NJF(Beta=1m Vto=-2)\nV1 a 0 1\nR1 a 0 1k\n.tran 1u 2u\n")
    assert any("JX" in w for w in nl.warnings)


def test_param_expressions_in_braces():
    nl = parse(".param f0=1k\n.param w={2*3.14159265*f0}\nV1 a 0 1\nR1 a b {w/1000}\nR2 b 0 {w/1000}\n.tran 1u 2u\n")
    assert next(e for e in nl.circuit.elements if e.name == "R1").r == pytest.approx(2 * math.pi, rel=1e-6)


# ---------------------------------------------------------------- unbalanced load flow and optimal power flow
from openpe.power import load_flow, opf, solve_qp, unbalanced_load_flow


def _feeder(phases=None):
    ps = PowerSystem("t", 10.0, 60.0)
    ps.add_bus("S", 13.8, "slack")
    ps.add_bus("A", 13.8)
    ps.add_bus("B", 13.8)
    ps.add_utility("U", "S", 1e6)
    ps.add_line("L1", "S", "A", 0.01, 0.04, b=0.01)
    ps.add_line("L2", "A", "B", 0.02, 0.05, b=0.01)
    ps.add_load("LD", "B", 4.0, pf=0.9, phases=phases)
    return ps


def test_unbalanced_equals_positive_sequence_when_balanced():
    ps = _feeder()
    u, b = unbalanced_load_flow(ps), load_flow(ps)
    assert u.converged
    for bus in ("A", "B"):
        assert np.allclose(np.abs(u.voltages[bus]), b.bus(bus).vm, atol=1e-6)
        assert u.vuf(bus) < 1e-9 and u.zero_sequence_pct(bus) < 1e-9
    assert sum(u.branch_loss_mw.values()) == pytest.approx(b.total_loss[0], rel=1e-3)


def test_unbalanced_loading_creates_negative_and_zero_sequence():
    u = unbalanced_load_flow(_feeder((0.6, 0.3, 0.1)))
    assert u.converged
    va = np.abs(u.voltages["B"])
    assert va[0] < va[1] < va[2] + 0.01 and va[0] < 0.92                       # heavy phase a sags most
    assert 1.0 < u.vuf("B") < 10.0 and u.zero_sequence_pct("B") > 1.0
    assert u.vuf("A") < u.vuf("B")                                              # unbalance grows along the feeder
    assert u.current_ka("L1")[0] > 3 * u.current_ka("L1")[2]
    assert "VUF" in u.to_text()
    # the same total power costs more loss when unbalanced
    assert sum(u.branch_loss_mw.values()) > sum(unbalanced_load_flow(_feeder()).branch_loss_mw.values())


def test_unbalanced_validation_and_psys_keyword():
    with pytest.raises(Exception):
        _feeder((0.5, 0.5, 0.5))
    from openpe.power.io import parse_psys, run_case
    text = ("system name=T base_mva=10 freq=60\nbus GRID kv=13.8\nbus A kv=13.8\nutility U bus=GRID mva_sc=1e6\n"
            "line L from=GRID to=A r=0.01 x=0.04\nload LD bus=A mw=2 pf=0.9 phases=0.5,0.3,0.2\n"
            "analysis unbalanced\nanalysis opf\nanalysis contingency\nanalysis pvcurve\n")
    case = parse_psys(text)
    out, res = run_case(case)
    assert res["unbalanced"].vuf("A") > 0.1 and "opf" in res and "pvcurve" in res


def test_qp_solver_matches_known_solution():
    # min (x1-1)^2 + (x2-2)^2  s.t. x1 + x2 = 1, x >= 0  ->  (0, 1)
    P, q = 2 * np.eye(2), np.array([-2.0, -4.0])
    A = np.array([[1.0, 1.0], [1.0, 0.0], [0.0, 1.0]])
    x, y, it, res = solve_qp(P, q, A, np.array([1.0, 0.0, 0.0]), np.array([1.0, np.inf, np.inf]))
    assert x == pytest.approx([0.0, 1.0], abs=1e-4)


def _opf_system(rate=None):
    ps = PowerSystem("o", 100.0, 60.0)
    for n in ("A", "B", "C"):
        ps.add_bus(n, 110, "slack" if n == "A" else "pq")
    ps.add_utility("U", "A", 1e5)
    ps.add_generator("G1", "B", 50, 0, mva=200)
    ps.add_generator("G2", "C", 50, 0, mva=200)
    ps.add_line("AB", "A", "B", 0.0, 0.1, rating_mva=rate)
    ps.add_line("BC", "B", "C", 0.0, 0.1)
    ps.add_line("AC", "A", "C", 0.0, 0.1)
    ps.add_load("L1", "C", 150, pf=0.95)
    return ps


COSTS = {"G1": (0, 20, 0.02), "G2": (0, 35, 0.01), "U": (0, 60, 0)}


def test_opf_economic_order_and_uniform_lmp():
    r = opf(_opf_system(), COSTS)
    assert r.converged and sum(r.dispatch.values()) == pytest.approx(150.0, abs=1e-3)
    assert r.dispatch["G1"] == pytest.approx(150.0, abs=0.01) and r.dispatch["U"] == pytest.approx(0.0, abs=0.01)
    assert set(round(v, 3) for v in r.lmp.values()) == {26.0}                    # b + 2 c P = 20 + 2*0.02*150
    assert r.cost == pytest.approx(20 * 150 + 0.02 * 150 ** 2, rel=1e-6)


def test_opf_congestion_separates_prices_and_matches_marginal_cost():
    r = opf(_opf_system(30.0), COSTS)
    assert r.dispatch["G1"] == pytest.approx(90.0, abs=0.05) and r.dispatch["G2"] == pytest.approx(60.0, abs=0.05)
    assert "AB" in r.binding and abs(r.flows["AB"]) == pytest.approx(30.0, abs=0.01)
    assert r.lmp["B"] == pytest.approx(20 + 2 * 0.02 * 90, abs=0.01)             # LMP = marginal cost of the unit at that bus
    assert r.lmp["C"] == pytest.approx(35 + 2 * 0.01 * 60, abs=0.01)
    assert r.lmp["A"] > r.lmp["C"] > r.lmp["B"]
    free = opf(_opf_system(), COSTS)
    assert r.cost > free.cost                                                    # a limit can only cost money


def test_opf_ac_adds_losses_and_reports_violations():
    ps = _opf_system()
    for br in ps.branches.values():
        br.r = 0.01
    r = opf(ps, COSTS, method="ac")
    assert r.ac is not None and r.losses_mw > 0
    assert sum(r.dispatch.values()) == pytest.approx(150.0 + r.losses_mw, abs=0.05)
    dc = opf(ps, COSTS)
    assert r.cost > dc.cost
    with pytest.raises(ValueError):
        opf(ps, COSTS, method="nonsense")


# ---------------------------------------------------------------- hardware / software in the loop
from openpe import hil

DT_HIL = 1e-6


def _hil_plant():
    c = pe.Circuit("buck hil")
    c.V("Vin", "in", "0", 48)
    c.S("Q", "in", "sw", "g")
    c.D("D", "0", "sw")
    c.L("L", "sw", "out", 100e-6)
    c.C("C", "out", "0", 100e-6)
    c.R("R", "out", "0", 6.0)
    c.add(pe.External("duty"), pe.PWM("g", "duty", 100e3))
    return c


def _hil_control():
    ctl = pe.Circuit("ctl")
    ctl.add(pe.VoltageSensor("vo", "out"), pe.Constant("vref", 12.0), pe.Sum("e", ["vref", "vo"], "+-"),
            pe.PI("duty", "e", kp=0.02, ki=60, lo=0, hi=0.9), pe.PWM("gate", "duty", 100e3))
    return ctl


def test_hil_frame_protocol():
    f = hil.pack(7, [1.5, -2.0, 3.25])
    assert hil.unpack(f) == (7, [1.5, -2.0, 3.25])
    for bad in (f[:-1], b"\x00" + f[1:], f[:5] + b"\x7f" + f[6:], b"", f + b"x"):
        with pytest.raises(ValueError):
            hil.unpack(bad)
    assert hil.crc16(b"123456789") == 0x29B1                                   # CRC-16/CCITT-FALSE check value


@pytest.mark.skipif(shutil.which("gcc") is None, reason="needs a C compiler")
def test_hil_c_controller_closes_the_loop_and_matches_offline_blocks():
    cc = hil.CController.from_circuit(_hil_control(), DT_HIL, outputs=["duty"])
    assert cc.in_names == ["vo"] and cc.out_names == ["duty"]
    r = hil.HILRunner(_hil_plant(), DT_HIL, ["V(out)"], ["duty"], cc, adaptive=True).run(8e-3)
    assert r.last(0.4e-3)["V(out)"].mean() == pytest.approx(12.0, abs=0.05)
    assert r.meta["hil"].steps == 8000 and r.meta["hil"].overruns == 0
    # the same controller built from blocks inside the plant circuit gives the same waveform
    off = _hil_plant()
    off.blocks = [b for b in off.blocks if not isinstance(b, pe.External)]
    off.add(pe.VoltageSensor("vo", "out"), pe.Constant("vref", 12.0), pe.Sum("e", ["vref", "vo"], "+-"),
            pe.PI("duty", "e", kp=0.02, ki=60, lo=0, hi=0.9))
    ref = off.simulate(DT_HIL, 8e-3, adaptive=True)
    assert np.max(np.abs(ref["V(out)"] - r["V(out)"])) < 1e-6


def test_hil_python_controller_and_realtime_pacing():
    ctrl = hil.PythonController(lambda t, s: [min(0.9, max(0.0, 0.25 + 0.05 * (12.0 - s[0])))])
    runner = hil.HILRunner(_hil_plant(), 20e-6, ["V(out)"], ["duty"], ctrl)
    t0 = __import__("time").perf_counter()
    r = runner.run(10e-3, realtime=True)
    wall = __import__("time").perf_counter() - t0
    assert wall >= 0.0095 and r.meta["hil"].steps == 500                       # paced to the wall clock
    assert 5.0 < r.last(1e-3)["V(out)"].mean() < 20.0
    with pytest.raises(ValueError):
        hil.HILRunner(_hil_plant(), 20e-6, ["V(out)"], ["duty"], hil.PythonController(lambda t, s: [0.1, 0.2])).run(1e-4)


@pytest.mark.skipif(shutil.which("gcc") is None, reason="needs a C compiler")
def test_hil_over_udp_with_emulated_device():
    cc = hil.CController.from_circuit(_hil_control(), 2e-6, outputs=["duty"])
    dev = hil.UDPDevice(cc).start()
    try:
        link = hil.LinkController(hil.UDPLink("127.0.0.1", dev.port, timeout=1.0))
        r = hil.HILRunner(_hil_plant(), 2e-6, ["V(out)"], ["duty"], link, adaptive=True).run(10e-3)
        assert dev.frames >= 5000 and dev.bad_frames == 0 and link.lost == 0
        assert r.last(0.3e-3)["V(out)"].mean() == pytest.approx(12.0, abs=0.3)
    finally:
        dev.stop()


def test_hil_link_errors_and_serial_without_pyserial():
    dev = hil.UDPDevice(hil.PythonController(lambda t, s: [0.0])).start()
    dev.stop()                                                                 # nothing answers any more
    lc = hil.LinkController(hil.UDPLink("127.0.0.1", dev.port, timeout=0.05), retries=1)
    with pytest.raises(TimeoutError):
        lc.exchange(0.0, [1.0])
    assert lc.lost == 2
    try:
        import serial  # noqa: F401
    except ImportError:
        with pytest.raises(ImportError):
            hil.SerialLink("/dev/null")


def test_external_block_netlist_letter():
    nl = parse("V1 a 0 1\nR1 a 0 1\nB1 EXT duty\n.tran 1u 3u\n")
    assert any(type(b).__name__ == "External" for b in nl.circuit.blocks)


# ---------------------------------------------------------------- FMI 2.0 co-simulation export / import
import xml.etree.ElementTree as ET
import zipfile

from openpe import fmu


@pytest.mark.skipif(shutil.which("gcc") is None, reason="needs a C compiler")
def test_fmu_export_structure_roundtrip_and_errors(tmp_path):
    path = str(tmp_path / "c.fmu")
    fmu.export_fmu(_hil_control(), 1e-6, path, name="BuckCtl", outputs=["duty"])
    with zipfile.ZipFile(path) as z:
        names = z.namelist()
        assert "modelDescription.xml" in names and "sources/fmi2_wrapper.c" in names and any(n.startswith("binaries/") for n in names)
        root = ET.fromstring(z.read("modelDescription.xml"))
    assert root.get("fmiVersion") == "2.0" and root.find("CoSimulation").get("modelIdentifier") == "BuckCtl"
    sv = {v.get("name"): v for v in root.find("ModelVariables")}
    assert sv["vo"].get("causality") == "input" and sv["duty"].get("causality") == "output"
    assert root.find("ModelStructure/Outputs/Unknown").get("index") == "2"
    # lock-step against the Python blocks
    f = fmu.FMU.load(path).instantiate()
    assert f.lib.fmi2GetVersion() == b"2.0"

    class Ctx:
        dt, t = 1e-6, 0.0
    blk = {b.outputs[0]: b for b in _hil_control().blocks}
    for b in blk.values():
        b.init(Ctx)
    for k in range(200):
        vo = 6.0 + 0.03 * k
        f.set_real(["vo"], [vo])
        f.do_step(1e-6)
        e = blk["e"].step([12.0, vo], Ctx)
        assert f.get_real(["duty"])[0] == pytest.approx(blk["duty"].step([e], Ctx), abs=1e-12)
    with pytest.raises(RuntimeError):
        f.do_step(1.5e-6)                                   # not a whole number of controller periods
    f.close()


@pytest.mark.skipif(shutil.which("gcc") is None, reason="needs a C compiler")
def test_fmu_block_closes_the_loop_and_rejects_bad_files(tmp_path):
    path = str(tmp_path / "c.fmu")
    fmu.export_fmu(_hil_control(), 1e-6, path, name="BuckCtl", outputs=["duty"])
    plant = _hil_plant()
    plant.blocks = [b for b in plant.blocks if not isinstance(b, pe.External)]
    plant.add(pe.VoltageSensor("vo", "out"), fmu.FMUBlock(["duty"], ["vo"], path))
    r = plant.simulate(1e-6, 8e-3, adaptive=True)
    assert r.last(0.4e-3)["V(out)"].mean() == pytest.approx(12.0, abs=0.1)
    bad = fmu.FMUBlock(["duty", "extra"], ["vo"], path)
    c = pe.Circuit("x")
    c.V("V", "a", "0", 1)
    c.R("R", "a", "0", 1)
    c.add(pe.VoltageSensor("vo", "a"), bad)
    with pytest.raises(ValueError):
        c.simulate(1e-6, 2e-6)
    evil = str(tmp_path / "evil.fmu")
    with zipfile.ZipFile(evil, "w") as z:
        z.writestr("../escape.txt", "x")
        z.writestr("modelDescription.xml", "<fmiModelDescription/>")
    with pytest.raises(ValueError):
        fmu.FMU.load(evil)
    src_only = str(tmp_path / "s.fmu")
    fmu.export_fmu(_hil_control(), 1e-6, src_only, name="S", outputs=["duty"], compile_binary=False)
    with pytest.raises(FileNotFoundError):
        fmu.FMU.load(src_only)


# ---------------------------------------------------------------- 2-D magnetostatic field solver
from openpe import fem


def _closed_ring(mu_r=2000.0, n=(140, 140)):
    """Square ring core (20 mm limbs) with a 50-turn winding on the left limb: conductors outside (+) and inside (-) the limb."""
    g = fem.Geometry(0.10, 0.10, n[0], n[1], depth=0.02)
    g.add_rect("core", 0.02, 0.02, 0.08, 0.08, mu_r=mu_r)
    g.add_rect("window", 0.04, 0.04, 0.06, 0.06)                           # air window
    g.add_rect("coil_out", 0.004, 0.03, 0.0195, 0.07, turns=50, sign=+1.0, coil="N")
    g.add_rect("coil_in", 0.0405, 0.03, 0.0595, 0.07, turns=50, sign=-1.0, coil="N")
    return g


def test_fem_gapped_core_includes_fringing_and_converges():
    kw = dict(center_leg=0.02, window_w=0.02, window_h=0.03, yoke=0.01, gap=4e-3, depth=0.02, turns=40, mu_r=2000)
    est = fem.gap_inductance_estimate(0.02, 0.02, 4e-3, 40, 0.2, 2000)
    vals = []
    for n in ((160, 120), (240, 180)):
        sol = fem.ee_core_inductor(n=n, **kw).solve(current=2.0, solver="cg")
        vals.append(sol.inductance)
        assert sol.inductance == pytest.approx(sol.inductance_energy, rel=1e-6)      # energy and flux-linkage routes agree
    assert 1.3 * est < vals[1] < 1.9 * est                                          # fringing raises L (about 1.5x for g/w = 0.2)
    assert vals[0] == pytest.approx(vals[1], rel=0.08)                              # grid convergence
    with pytest.warns(UserWarning):
        fem.ee_core_inductor(n=(40, 30), **dict(kw, gap=1e-3))


def test_fem_closed_core_matches_mean_path_formula_and_scales():
    sol = _closed_ring().solve(current=1.0, solver="cg")
    l_mean, area = 4 * 0.04, 0.02 * 0.02          # centreline of the 20 mm limbs is a 40 mm square
    est = fem.MU0 * 2000 * 50 ** 2 * area / l_mean
    assert sol.inductance == pytest.approx(est, rel=0.35)                            # corner and leakage effects at 2-D accuracy
    two = _closed_ring().solve(current=2.0, solver="cg")
    assert two.inductance == pytest.approx(sol.inductance, rel=1e-6)               # linear: L independent of current
    assert two.b_max("core") == pytest.approx(2 * sol.b_max("core"), rel=1e-5)
    hi = _closed_ring(mu_r=20000).solve(current=1.0, solver="cg")
    assert hi.inductance > 1.5 * sol.inductance                                      # more permeable core, more inductance


def test_fem_saturation_lowers_inductance(tmp_path):
    bh = [(0.5, 100.0), (1.0, 300.0), (1.4, 1500.0), (1.7, 8000.0), (2.0, 40000.0)]     # a silicon-steel-like curve
    kw = dict(center_leg=0.02, window_w=0.02, window_h=0.03, yoke=0.01, gap=2e-3, depth=0.02, turns=60, bh=bh, n=(160, 120))
    g = fem.ee_core_inductor(**kw)
    rows = g.solve(current=0.5, solver="cg").saturation_curve([0.5, 5.0, 40.0], solver="cg")
    assert rows[0][1] > rows[1][1] > rows[2][1] and rows[2][2] > rows[0][2]
    vtk = fem.ee_core_inductor(**kw).solve(current=1.0, solver="cg").to_vtk(str(tmp_path / "f.vtk"))
    head = open(vtk).read(400)
    assert "DATASET STRUCTURED_POINTS" in head and "DIMENSIONS 160 120 1" in head
    fig = fem.ee_core_inductor(**kw).solve(current=1.0, solver="cg").plot(str(tmp_path / "f.png"))
    assert (tmp_path / "f.png").stat().st_size > 5000 and fig is not None


def test_fem_scipy_backend_matches_cg_when_available():
    try:
        import scipy.sparse  # noqa: F401
    except ImportError:
        pytest.skip("SciPy not installed")
    kw = dict(center_leg=0.02, window_w=0.02, window_h=0.03, yoke=0.01, gap=4e-3, depth=0.02, turns=40, mu_r=2000, n=(120, 90))
    a = fem.ee_core_inductor(**kw).solve(current=2.0, solver="cg").inductance
    b = fem.ee_core_inductor(**kw).solve(current=2.0, solver="scipy").inductance
    assert a == pytest.approx(b, rel=1e-4)


def test_fem_input_validation():
    with pytest.raises(ValueError):
        fem.Geometry(0.1, 0.1, 4, 4)
    g = fem.Geometry(0.1, 0.1, 40, 40)
    with pytest.raises(ValueError):
        g.add_rect("x", 0.0, 0.0, 0.2, 0.05)
    g.add_rect("tiny", 0.0501, 0.0501, 0.0502, 0.0502, mu_r=100)
    with pytest.raises(ValueError):
        g.solve()


# ---------------------------------------------------------------- solver speed: element banks and sparse LU
from openpe import benchmark
from openpe.simulator import Simulator


def _compare(a, b, tol):
    assert a.names == b.names
    assert max(float(np.max(np.abs(a[k] - b[k]))) for k in a.names) <= tol


def test_element_banks_reproduce_the_per_element_path_exactly():
    c = benchmark.ladder(60)
    banked = Simulator(c, 2e-6, 1e-3, sparse_min=10 ** 9).run()
    plain = Simulator(c, 2e-6, 1e-3, banks=False, sparse_min=10 ** 9).run()
    _compare(banked, plain, 1e-12)
    s = Simulator(c, 2e-6, 1e-4)
    assert {b.kind for b in s.banks} == {"R", "C", "L"} and not any(e.name.startswith("R1") for e in s.loose if type(e).__name__ == "Resistor")
    small = Simulator(benchmark.buck(), 1e-6, 1e-5)
    assert small.banks == []                                                    # tiny circuits keep the plain path


def test_banks_follow_value_changes_and_initial_conditions():
    def build():
        c = pe.Circuit("rc")
        c.V("V1", "in", "0", 5.0)
        for k in range(10):
            c.R(f"R{k}", "in" if k == 0 else f"n{k}", f"n{k + 1}", 100.0)
            c.C(f"C{k}", f"n{k + 1}", "0", 1e-6, ic=0.5 if k == 3 else 0.0)
            c.L(f"L{k}", f"n{k + 1}", f"q{k}", 1e-4, ic=0.01 if k == 2 else 0.0)
            c.R(f"Q{k}", f"q{k}", "0", 1e3)
        c.at(2e-4, "R4", 470.0)
        c.at(4e-4, "C5", 2e-6)
        return c
    a = Simulator(build(), 2e-6, 8e-4, sparse_min=10 ** 9).run()
    b = Simulator(build(), 2e-6, 8e-4, banks=False, sparse_min=10 ** 9).run()
    _compare(a, b, 1e-12)
    assert a.meta["stats"]["value_changes"] == 2


def test_banks_with_nonlinear_device_and_substep_restore():
    c = benchmark.ladder(40)
    c.add(pe.PNDiode("Dz", "n10", "0", is_=1e-12))
    banked = Simulator(c, 2e-6, 5e-4).run()
    plain = Simulator(c, 2e-6, 5e-4, banks=False).run()
    _compare(banked, plain, 1e-9)


def test_sparse_lu_matches_dense_on_a_large_circuit():
    import time
    c = benchmark.ladder(300)

    def timed(**kw):
        best, last = float("inf"), None
        for _ in range(3):                                     # best of three: a busy CI worker must not fail the test
            sim = Simulator(c, 2e-6, 4e-4, **kw)
            t0 = time.perf_counter()
            res = sim.run()
            best, last = min(best, time.perf_counter() - t0), (sim, res)
        return best, last
    t_dense, (d, dense) = timed(sparse_min=10 ** 9)
    t_sparse, (s, sparse) = timed(sparse_min=100)
    if not s.sparse_ok:
        pytest.skip("SciPy not installed")
    _compare(dense, sparse, 1e-9)
    assert s._sparse_used and not d._sparse_used            # the sparse path really ran
    assert t_sparse < 4.0 * t_dense                         # timing is machine-dependent: only guard against a gross regression


def test_benchmark_runs_and_cli(capsys):
    out = benchmark.run(quick=True, verbose=False)
    assert len(out) == 5 and all(v[0] > 0 for v in out.values())
    from openpe.__main__ import main
    assert main(["bench", "--quick"]) == 0
    assert "steps/s" in capsys.readouterr().out


# ---------------------------------------------------------------- cross-simulator validation against ngspice
from openpe import crossval

needs_ngspice = pytest.mark.skipif(crossval.ngspice_path() is None, reason="ngspice not installed")


@needs_ngspice
def test_crossval_all_cases_agree_with_ngspice():
    rows = crossval.run()
    bad = [crossval.format_row(r) for r in rows if not r.passed]
    assert not bad, "\n".join(bad)
    assert len(rows) >= 14
    assert "agree with ngspice" in crossval.report(rows)


@needs_ngspice
def test_crossval_detects_a_wrong_model(monkeypatch):
    """A deliberately wrong model must show up as a failure, otherwise the comparison proves nothing."""
    from openpe import elements as el
    orig = el.Capacitor.__init__

    def bad(self, name, a, b, c, ic=0.0):
        orig(self, name, a, b, c * 1.2, ic)
    monkeypatch.setattr(el.Capacitor, "__init__", bad)
    assert not crossval.case_rc_step().passed


def test_crossval_cli_message_without_ngspice(monkeypatch, capsys):
    monkeypatch.setattr(crossval, "ngspice_path", lambda: None)
    from openpe.__main__ import main
    assert main(["validate", "--ngspice"]) == 2
    assert "ngspice not found" in capsys.readouterr().out
    with pytest.raises(RuntimeError):
        crossval.run()


def test_noise_of_bjt_and_mosfet_and_flicker():
    import numpy as np
    import openpe as pe
    from openpe.core import devices as dv
    q, k_b, t_k = 1.602176634e-19, 1.380649e-23, 300.15
    # BJT in the forward-active region with an ideal base drive: output noise = RC * sqrt(2 q Ic + 4 k T / RC)
    c = pe.Circuit()
    c.add(pe.VoltageSource("V1", "vcc", "0", 10.0), pe.VoltageSource("VB", "b", "0", 0.62), pe.Resistor("RC", "vcc", "out", 1e3))
    c.add(dv.BJT("Q1", "out", "b", "0", "npn", is_=1e-14, bf=100))
    r = c.simulate(1e-6, 2e-6)
    ic = abs(float(r["I(Q1)"][-1]))
    n = c.noise("out", [1e3])
    assert "Q1.ic" in n.contrib and "Q1.ib" in n.contrib
    assert n.onoise[0] == pytest.approx(1e3 * np.sqrt(2 * q * ic + 4 * k_b * t_k / 1e3), rel=0.05)
    # MOSFET in saturation: channel noise 4kT (2/3) gm into the load resistor; flicker adds a 1/f contribution
    def stage(kf):
        c = pe.Circuit()
        c.add(pe.VoltageSource("V1", "vdd", "0", 5.0), pe.VoltageSource("VG", "g", "0", 1.4), pe.Resistor("RL", "vdd", "out", 2e3))
        c.add(dv.MOSFET("M1", "out", "g", "0", "nmos", vto=1.0, kp=2e-4, w=10, l=1, lam=0.0, kf=kf))
        return c
    gm = 2e-3 * 0.4
    n0 = stage(0.0).noise("out", [1e3, 1e5])
    assert n0.contrib["M1.channel"][0] ** 2 == pytest.approx(4 * k_b * t_k * (2 / 3) * gm * (2e3 / (1 + 0)) ** 2, rel=0.1)
    nf = stage(1e-22).noise("out", [10.0, 100.0, 1e6])
    fl = nf.contrib["M1.flicker"]
    assert fl[0] / fl[1] == pytest.approx(np.sqrt(10.0), rel=0.02) and fl[2] < 0.01 * fl[0]      # density falls as 1/sqrt(f)
    assert nf.onoise[0] > n0.onoise[0]
