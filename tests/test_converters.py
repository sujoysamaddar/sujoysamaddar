"""Power converters: averaged small-signal models, compensator design, the topology library (design equations and switching-level netlists),
magnetics design and the new control blocks."""
import json
import math
import threading
import urllib.request

import numpy as np
import pytest

from openpe import converters as cv, magnetics as mg, netlist, smallsignal as ss
from openpe.server import converter_design, make_server


def sim(text):
    r = netlist.parse(text).run()
    return r if hasattr(r, "data") else r[0]


def tail_mean(r, key="V(out)", frac=0.7):
    t, v = np.array(r.t), np.array(r.data[key])
    m = t > t[-1] * frac
    return float(v[m].mean()), float(v[m].max() - v[m].min())


# ---------------------------------------------------------------- transfer functions
def test_tf_algebra_and_step():
    g = ss.TF([1.0], [1e-6, 2 * 0.5 * 1e-3, 1.0])                          # wn = 1000 rad/s, damping 0.5 (a second-order low-pass)
    assert g.dc_gain == pytest.approx(1.0) and g.is_stable() and not ss.TF([1], [1, -1]).is_stable()
    t = np.linspace(0, 0.02, 2001)
    y = g.step(t)
    assert y[-1] == pytest.approx(1.0, abs=1e-3) and y.max() == pytest.approx(1 + math.exp(-math.pi * 0.5 / math.sqrt(1 - 0.25)), abs=2e-3)
    assert (g * g).dc_gain == pytest.approx(1.0) and len((g * g).den) == 5
    cl = ss.TF([10.0], [1.0, 0.0]).feedback()
    assert cl.dc_gain == pytest.approx(1.0) and cl.poles()[0].real == pytest.approx(-10.0)
    assert abs(g.at(1000 / (2 * math.pi))) == pytest.approx(1.0, rel=1e-6)                           # |G(j wn)| = 1 / (2 zeta)
    assert ss.TF([1], [1, 0]).step(np.linspace(0, 1, 101))[-1] == pytest.approx(1.0, rel=1e-6)       # an integrator ramps
    with pytest.raises(ValueError):
        ss.TF([1, 0, 0], [1, 1]).step(t)


def test_margins_of_a_known_loop():
    loop = ss.TF([100.0], [1.0, 0.0]) * ss.TF([1.0], [1 / 2000.0, 1.0])                         # integrator and a pole at 2 krad/s, crossover ~ 100 rad/s
    m = ss.margins(loop, 0.01, 1e5)
    assert m["fc"] * 2 * math.pi == pytest.approx(100.0, rel=0.02) and m["pm"] == pytest.approx(90 - math.degrees(math.atan(100 / 2000)), abs=1.0)
    assert m["f180"] is None
    three = ss.TF([1e6], [1.0, 0.0]) * ss.TF([1.0], [1e-4, 1.0]) * ss.TF([1.0], [1e-4, 1.0])
    mm = ss.margins(three, 0.01, 1e6)
    assert mm["gm_db"] is not None and mm["gm_db"] < 0 and mm["pm"] < 0                                   # unstable by construction


# ---------------------------------------------------------------- averaged models
def test_buck_model_matches_the_textbook_transfer_function():
    m = ss.averaged_model("buck", 24, 12, 100e-6, 100e-6, 3.0)
    ref = ss.TF([24], [100e-6 * 100e-6, 100e-6 / 3.0, 1])
    f = np.logspace(2, 4.5, 12)
    assert np.allclose(m.gvd.freq_response(f)["mag_db"], ref.freq_response(f)["mag_db"], atol=1e-6)
    assert np.allclose(m.gvd.freq_response(f)["phase_deg"], ref.freq_response(f)["phase_deg"], atol=1e-6)
    assert m.duty == pytest.approx(0.5) and m.gvg.dc_gain == pytest.approx(0.5) and m.rhp_zero_hz is None
    assert m.zout.dc_gain == pytest.approx(0.0, abs=1e-9) or m.zout.dc_gain >= 0


def test_boost_and_buckboost_have_the_right_half_plane_zero():
    L, C, R, vin, vo = 47e-6, 220e-6, 3.0, 12.0, 24.0
    m = ss.averaged_model("boost", vin, vo, L, C, R)
    D = m.duty
    ref = ss.TF([-vo / (1 - D) * L / ((1 - D) ** 2 * R), vo / (1 - D)], [L * C / (1 - D) ** 2, L / (R * (1 - D) ** 2), 1])
    f = np.logspace(2, 4.5, 10)
    assert np.allclose(m.gvd.freq_response(f)["mag_db"], ref.freq_response(f)["mag_db"], atol=1e-6)
    assert m.rhp_zero_hz == pytest.approx((1 - D) ** 2 * R / (2 * math.pi * L), rel=1e-6) and m.gvg.dc_gain == pytest.approx(1 / (1 - D))
    bb = ss.averaged_model("buckboost", 12, 12, L, C, R)
    assert bb.duty == pytest.approx(0.5) and bb.rhp_zero_hz == pytest.approx((1 - 0.5) ** 2 * R / (0.5 * 2 * math.pi * L), rel=1e-6)
    lossy = ss.averaged_model("boost", vin, vo, L, C, R, rl=0.05, rc=0.02)
    assert lossy.duty > D and lossy.esr_zero_hz == pytest.approx(1 / (2 * math.pi * 0.02 * C))


def test_coupled_converter_models():
    se = ss.averaged_model("sepic", 12, 24, 100e-6, 100e-6, 24.0, L2=100e-6, Cs=10e-6)
    assert se.duty == pytest.approx(2 / 3) and se.gvd.dc_gain == pytest.approx(12 / (1 / 3) ** 2) and len(se.gvd.den) == 5 and se.gvd.is_stable()
    ck = ss.averaged_model("cuk", 12, 24, 100e-6, 100e-6, 24.0, L2=100e-6, C1=10e-6)
    assert ck.duty == pytest.approx(2 / 3) and ck.gvd.dc_gain == pytest.approx(108.0)
    fb = ss.averaged_model("flyback", 48, 12, 200e-6, 100e-6, 6.0, n=2.0)
    D = fb.duty
    assert D == pytest.approx(1 / 3) and fb.rhp_zero_hz == pytest.approx((1 - D) ** 2 * 6.0 * 4 / (D * 200e-6) / (2 * math.pi), rel=1e-6)
    with pytest.raises(ValueError):
        ss.averaged_model("buck", 12, 24, 1e-4, 1e-4, 3.0)                                                 # a buck cannot step up
    with pytest.raises(ValueError):
        ss.averaged_model("cyclo", 12, 24, 1e-4, 1e-4, 3.0)


def test_averaged_model_against_the_switching_simulation():
    """Control-to-output gain of a switching boost converter by small-signal injection against its averaged model."""
    import openpe as pe
    L, C, R, VIN, FSW = 47e-6, 220e-6, 6.0, 12.0, 50e3
    m = ss.averaged_model("boost", VIN, 24.0, L, C, R)

    def build():
        c = pe.Circuit("boost")
        c.V("Vin", "in", "0", VIN)
        c.L("L1", "in", "sw", L, ic=4.0)
        c.S("Q1", "sw", "0", "g")
        c.D("D1", "sw", "out")
        c.C("C1", "out", "0", C, ic=24.0)
        c.R("RL", "out", "0", R)
        c.add(pe.Constant("ac_pert", 0.0), pe.Constant("D0", m.duty), pe.Sum("d", ["D0", "ac_pert"]), pe.PWM("g", "d", freq=FSW, carrier="sawtooth"),
              pe.VoltageSensor("vo", "out"))
        return c
    freqs = np.array([150.0, 500.0, 1500.0])
    resp = pe.ac_sweep(build, freqs, measure="vo", amplitude=0.01, dt=0.1e-6, t_settle=12e-3, cycles=3)
    model = m.gvd.freq_response(freqs)
    assert np.allclose(resp["mag_db"], model["mag_db"], atol=1.5)
    diff = (resp["phase_deg"] - model["phase_deg"] + 180.0) % 360.0 - 180.0                       # phases agree modulo a full turn
    assert np.all(np.abs(diff) < 15.0)


# ---------------------------------------------------------------- compensators
def test_compensator_designs_hit_the_requested_margin():
    buck = ss.averaged_model("buck", 24, 12, 40e-6, 100e-6, 2.4, rl=0.02, rc=0.02).gvd
    for kind, fc in (("type3", 8e3), ("type2", 8e3)):
        try:
            c = ss.design_compensator(buck, fc, 60, kind)
        except ValueError:
            continue
        mg_ = ss.margins(c.tf * buck, fc / 100, fc * 100)
        assert mg_["fc"] == pytest.approx(fc, rel=0.1) and mg_["pm"] == pytest.approx(60, abs=3) and (c.tf * buck).feedback().is_stable()
    c3 = ss.design_compensator(buck, 8e3, 60, "type3")
    assert c3.kind == "type3" and c3.wz < 2 * math.pi * 8e3 < c3.wp and "type3" in c3.to_text()
    low = ss.design_compensator(buck, 300.0, 60, "pi")                                                     # well below the filter resonance a PI is enough
    m = ss.margins(low.tf * buck, 1, 1e5)
    assert m["fc"] == pytest.approx(300.0, rel=0.1) and m["pm"] >= 55 and low.kp > 0 and low.ki > 0
    with pytest.raises(ValueError):
        ss.design_compensator(buck, 8e3, 60, "type2")                                                      # a -180 degree plant needs more lead than type 2 gives
    with pytest.raises(ValueError):
        ss.design_compensator(buck, 8e3, 60, "pid9")


def test_auto_compensator_for_every_modelled_topology():
    for top, args in (("buck", (24, 12, 5, 100e3)), ("boost", (12, 24, 2, 100e3)), ("buckboost", (12, 12, 2, 100e3)), ("sepic", (12, 24, 1, 100e3)),
                      ("cuk", (12, 24, 1, 100e3)), ("flyback", (48, 12, 2, 100e3))):
        d = cv.design(top, *args)
        rhp = d.model.rhp_zero_hz
        comp, m = ss.auto_compensator(d.model.gvd, min(args[3] / 12, rhp / 5 if rhp else 1e9), 60)
        loop = comp.tf * d.model.gvd
        assert loop.feedback().is_stable() and m["pm"] > 50 and (m["gm_db"] is None or m["gm_db"] > 6), (top, m)


def test_resonance_cancelling_compensator():
    d = cv.design("boost", 12, 24, 2, 50e3, rc=0.02)
    w0, z = ss.resonance(d.model.gvd)
    assert w0 / (2 * math.pi) == pytest.approx(d.model.f0_hz, rel=0.2) and 0 < z < 0.5
    c = ss.design_notch_compensator(d.model.gvd, 600.0, 0.3, 3.0)
    assert c.kind == "type3c" and c.wz == pytest.approx(w0) and "complex zeros" in c.to_text()
    assert abs((c.tf * d.model.gvd).at(600.0)) == pytest.approx(1.0, rel=1e-6)                       # K puts 0 dB at the design frequency
    comp, m = ss.auto_compensator(d.model.gvd, d.model.rhp_zero_hz / 5, 60)
    assert comp.kind == "type3c" and m["fc"] > 400 and m["pm"] > 52 and m["gm_db"] > 6               # the resonance-cancelling form beats a PI that must stay far below it
    with pytest.raises(ValueError):
        ss.design_notch_compensator(ss.TF([1.0], [1e-3, 1.0]), 100.0)                                 # no resonance in a first-order plant


def test_plot_loop(tmp_path):
    d = cv.design("buck", 24, 12, 5, 100e3)
    comp, _ = ss.auto_compensator(d.model.gvd, 8e3, 60)
    ss.plot_loop(d.model.gvd, comp, save=str(tmp_path / "l.png"))
    assert (tmp_path / "l.png").stat().st_size > 5000


def test_ccm_boundary():
    lc = ss.critical_inductance("buck", 24, 12, 1.0, 100e3)
    assert lc == pytest.approx((1 - 0.5) * 12 / (2 * 100e3 * 1.0))
    assert ss.is_ccm("buck", 24, 12, 1.0, 2 * lc, 100e3) and not ss.is_ccm("buck", 24, 12, 1.0, 0.5 * lc, 100e3)
    assert ss.critical_inductance("boost", 12, 24, 1.0, 100e3) == pytest.approx(0.5 * 0.25 * 24 / (2 * 100e3))


# ---------------------------------------------------------------- design equations
def test_buck_boost_design_equations():
    d = cv.design("buck", 24, 12, 5, 100e3, ripple_i=0.3, ripple_v=0.01)
    assert d.parts["L"] == pytest.approx((24 - 12) * 0.5 / (100e3 * 0.3 * 5)) and d.parts["C"] == pytest.approx(0.3 * 5 / (8 * 100e3 * 0.01 * 12))
    assert d.mode == "CCM" and d.stress["iL_peak"] == pytest.approx(5.75) and d.stress["v_switch"] == 24 and 0.5 < d.duty < 0.56
    b = cv.design("boost", 12, 24, 2, 100e3)
    assert b.stress["iL_avg"] == pytest.approx(4.0) and b.parts["L"] == pytest.approx(12 * 0.5 / (100e3 * 0.3 * 4)) and b.stress["v_switch"] == 24
    bb = cv.design("buckboost", 12, 12, 2, 100e3)
    assert bb.stress["v_switch"] == 24 and bb.stress["iL_avg"] == pytest.approx(4.0)
    light = cv.design("buck", 24, 12, 5, 100e3, ripple_i=0.3)
    assert light.mode == "CCM" and cv.design("buck", 24, 12, 0.05, 100e3, ripple_i=0.3).mode == "CCM"      # the design sets L for its own load; DCM shows when L is small
    se = cv.design("sepic", 12, 24, 1, 100e3)
    assert se.stress["v_switch"] == pytest.approx(36) and se.parts["L1"] == pytest.approx(12 * (2 / 3) / (100e3 * 0.3 * 2))
    fb = cv.design("flyback", 48, 12, 2, 100e3)
    assert fb.parts["n"] == pytest.approx(48 * 0.45 / (12.5 * 0.55)) and fb.stress["v_switch"] > 48 + fb.parts["n"] * 12
    for bad in (("buck", 12, 24, 1, 1e5), ("boost", 24, 12, 1, 1e5), ("buck", -1, 5, 1, 1e5), ("nope", 12, 5, 1, 1e5)):
        with pytest.raises(ValueError):
            cv.design(*bad)
    assert "estimated losses" in d.to_text() and "right-half-plane" in b.to_text()


def test_efficiency_estimate():
    d = cv.design("buck", 24, 12, 5, 100e3)
    full = d.efficiency(5.0)
    assert 0.9 < full["efficiency"] < 0.99 and full["total"] == pytest.approx(sum(full["losses"].values()))
    fast = cv.design("buck", 24, 12, 5, 500e3)
    assert fast.efficiency(5.0)["losses"]["switching"] > 4.5 * full["losses"]["switching"] and fast.efficiency(5.0)["efficiency"] < full["efficiency"]
    sync = cv.design("buck", 24, 12, 5, 100e3, vf=0.1)                                   # a synchronous-rectifier-like low drop
    assert sync.efficiency(5.0)["efficiency"] > full["efficiency"]
    curve = d.efficiency_curve([0.5, 2.5, 5.0])
    assert [round(c[0], 1) for c in curve] == [0.5, 2.5, 5.0] and all(0 < c[1] < 1 for c in curve)
    for top, args in (("sepic", (12, 24, 1, 1e5)), ("cuk", (12, 24, 1, 1e5)), ("flyback", (48, 12, 2, 1e5)), ("llc", (400, 48, 4, 1e5)), ("dab", (400, 400, 5, 5e4)),
                      ("inverter", (400, 230, 5, 2e4)), ("inverter3", (700, 230, 10, 2e4))):
        e = cv.design(top, *args).efficiency(args[2])
        assert 0.8 < e["efficiency"] < 1.0, (top, e)


def test_llc_and_dab_design():
    d = cv.design("llc", 400, 48, 4, 100e3)
    st = d.stress
    assert st["gain_at_resonance"] == pytest.approx(1.0, rel=1e-6) and st["turns_ratio_np_ns"] == pytest.approx(400 / 96)
    assert d.parts["Lm"] == pytest.approx(st["Ln"] * d.parts["Lr"]) and 1 / (2 * math.pi * math.sqrt(d.parts["Lr"] * d.parts["Cr"])) == pytest.approx(100e3, rel=1e-6)
    fn, g = d.gain_curve()
    assert g.max() > 1.05 and g[np.argmin(np.abs(fn - 1.0))] == pytest.approx(1.0, rel=1e-6) and g[-1] < g[np.argmin(np.abs(fn - 1.0))]      # boost below, buck above resonance
    assert cv.llc_gain(1.0, 5.0, 0.3) == pytest.approx(1.0)
    dab = cv.design("dab", 400, 400, 5, 50e3)
    phi = 2 * math.pi * dab.duty
    p = 400 * (dab.parts["n"] * 400) * phi * (math.pi - phi) / (2 * math.pi ** 2 * 50e3 * dab.parts["L"])
    assert p == pytest.approx(400 * 5, rel=1e-6) and dab.stress["phase_shift_deg"] == pytest.approx(30.0)
    with pytest.raises(ValueError, match="too low"):
        cv.design("inverter", 300, 230, 5, 2e4)


# ---------------------------------------------------------------- switching-level simulation of the generated netlists
@pytest.mark.parametrize("top,args,target", [("buck", (24, 12, 5, 100e3), 12.0), ("boost", (12, 24, 2, 100e3), 24.0), ("buckboost", (12, 12, 2, 100e3), -12.0),
                                               ("sepic", (12, 24, 1, 100e3), 24.0), ("cuk", (12, 24, 1, 100e3), -24.0), ("flyback", (48, 12, 2, 100e3), 12.0)])
def test_open_loop_netlists_reach_the_output_voltage(top, args, target):
    d = cv.design(top, *args)
    vo, pp = tail_mean(d.run("open"))
    assert vo == pytest.approx(target, rel=0.02), (top, vo)
    assert pp < 0.06 * abs(target)


def test_llc_and_dab_netlists():
    llc = cv.design("llc", 400, 48, 4, 100e3)
    vo, pp = tail_mean(llc.run("open"), frac=0.6)
    assert vo == pytest.approx(48.0, rel=0.08) and pp < 3.0
    dab = cv.design("dab", 400, 400, 5, 50e3)
    vo, _ = tail_mean(dab.run("open"), frac=0.6)
    assert vo == pytest.approx(400.0, rel=0.04)
    p_half = cv.design("dab", 400, 400, 5, 50e3).netlist(phase=0.0)                                  # no phase shift, no power
    assert "phase shift 0.0 degrees" in p_half


def test_inverter_netlists():
    d = cv.design("inverter", 400, 230, 5, 10e3)
    r = sim(d.netlist("open", tstop=0.08))
    v = np.array(r.data["V(fa,fb)"] if "V(fa,fb)" in r.data else r["V(fa,fb)"])
    t = np.array(r.t)
    seg = v[t > 0.04]
    rms = float(np.sqrt(np.mean(seg ** 2)))
    assert rms == pytest.approx(230.0, rel=0.06)
    d3 = cv.design("inverter3", 700, 230, 10, 10e3)
    r3 = sim(d3.netlist("open", tstop=0.08))
    v3 = np.array(r3["V(fa,n)"])[np.array(r3.t) > 0.04]
    assert float(np.sqrt(np.mean(v3 ** 2))) == pytest.approx(230.0, rel=0.06)


@pytest.mark.parametrize("top,args", [("buck", (24, 12, 5, 100e3)), ("flyback", (48, 12, 2, 100e3)), ("boost", (12, 24, 2, 50e3))])
def test_closed_loop_netlists_regulate(top, args):
    d = cv.design(top, *args, rc=0.02 if top != "flyback" else 0.0)
    vo, pp = tail_mean(d.run("auto"), frac=0.75)
    assert vo == pytest.approx(args[1], rel=0.005), (top, vo)
    assert d.compensator.kind in ("pi", "type2", "type3", "type3c") and d.loop_margins["pm"] > 50


def test_closed_loop_rejects_a_load_step():
    d = cv.design("buck", 24, 12, 5, 100e3, rc=0.01)
    text = d.netlist("auto", tstop=2.0e-3).replace(".tran", ".change 1m Rload 1.6\n.tran", 1)         # 5 A -> 7.5 A
    r = sim(text)
    t, v = np.array(r.t), np.array(r.data["V(out)"])
    assert abs(v[(t > 0.9e-3) & (t < 1.0e-3)].mean() - 12) < 0.05
    assert v[t > 1e-3].min() > 11.4                                                                     # a dip, not a collapse
    assert abs(v[t > 1.8e-3].mean() - 12) < 0.1


SPECS = {"buck": (24, 12, 5, 1e5), "boost": (12, 24, 1, 1e5), "buckboost": (12, 12, 2, 1e5), "sepic": (12, 24, 1, 1e5), "cuk": (12, 24, 1, 1e5),
         "flyback": (48, 12, 2, 1e5), "llc": (400, 48, 4, 1e5), "dab": (400, 400, 5, 5e4), "inverter": (400, 230, 5, 1e4), "inverter3": (700, 230, 10, 1e4)}


def test_every_topology_gives_a_parseable_netlist():
    assert set(SPECS) == set(cv.TOPOLOGIES)
    for top, args in SPECS.items():
        nl = netlist.parse(cv.design(top, *args).netlist("open"))
        assert nl.tran and nl.circuit.title


# ---------------------------------------------------------------- magnetics
def test_inductor_design_obeys_its_own_limits():
    d = mg.design_inductor(47e-6, 6.0, 5.2, 100e3, di_pp=1.5)
    assert d.b_peak <= 0.28 + 1e-9 and d.b_peak == pytest.approx(47e-6 * 6.0 / (d.turns * d.ae_mm2 * 1e-6))
    assert d.window_fill <= 0.3 and d.gap_mm > 0 and d.isat > 6.0 and d.p_total > 0 and d.d_t > 0
    assert d.b_ac == pytest.approx(47e-6 * 1.5 / (2 * d.turns * d.ae_mm2 * 1e-6))
    assert d.al_nh() == pytest.approx(47e-6 / d.turns ** 2 * 1e9)
    assert d.spice_line("L1", "a", "b").startswith("L1 a b 4.7e-05 isat=")
    big = mg.design_inductor(220e-6, 3.0, 2.5, 100e3)
    small = mg.design_inductor(10e-6, 3.0, 2.5, 100e3)
    assert big.turns > small.turns
    heavy = mg.design_inductor(47e-6, 20.0, 18.0, 100e3)
    assert CORES_SIZE(heavy.core) > CORES_SIZE(d.core)
    with pytest.raises(ValueError, match="no catalogue core"):
        mg.design_inductor(5e-3, 80.0, 70.0, 100e3)
    line = d.spice_line("L1", "sw", "out")
    nl = netlist.parse(f"V1 a 0 DC 12\nR1 a b 1\n{line}\nR2 out 0 1\n.tran 1u 10u\n".replace("sw", "b"))      # the line is valid netlist input (saturable inductor)
    assert nl.circuit is not None


def CORES_SIZE(name):
    ae, le, *_ = mg.CORES[name]
    return ae * le


def test_flyback_and_forward_transformers():
    f = mg.design_flyback_transformer(60e-6, 3.5, 1.8, 4.0, 100e3, 2.0)
    assert f.kind == "flyback transformer" and f.secondary["turns"] == round(f.turns / 4.0) and f.gap_mm > 0
    x = mg.design_transformer(400, 500, 100e3, 8.0, topology="halfbridge")
    assert x.kind == "transformer" and x.secondary["turns"] == round(x.turns / 8.0) and x.window_fill <= 0.25 and math.isinf(x.isat)
    # volt-seconds: a half bridge swings the flux +/-; delta B = vp / (4 f N Ae) at 50 % each way
    assert x.b_peak == pytest.approx(400 * 0.5 / (100e3 * x.turns * x.ae_mm2 * 1e-6) / 2, rel=1e-6) and x.b_peak <= 0.12 + 1e-9
    fwd = mg.design_transformer(48, 200, 100e3, 4.0)
    assert fwd.b_peak == pytest.approx(48 * 0.45 / (100e3 * fwd.turns * fwd.ae_mm2 * 1e-6)) and fwd.b_peak <= 0.12 + 1e-9
    with pytest.raises(ValueError):
        mg.design_transformer(1000, 20000, 20e3, 1.0)


def test_magnetics_physics_helpers():
    assert mg.skin_depth(100e3) == pytest.approx(0.2e-3 * 1.05, rel=0.15)
    assert mg.dowell_factor(0.05e-3, mg.skin_depth(100e3), 1) == pytest.approx(1.0, abs=0.01)
    assert mg.dowell_factor(1.0e-3, mg.skin_depth(100e3), 4) > mg.dowell_factor(1.0e-3, mg.skin_depth(100e3), 1) > 2.0
    assert mg.core_loss_density(100e3, 0.1) == pytest.approx(80e3) and mg.core_loss_density(100e3, 0.2) == pytest.approx(80e3 * 2 ** 2.6)
    assert mg.core_loss_density(200e3, 0.1) == pytest.approx(80e3 * 2 ** 1.5)
    assert mg.temperature_rise(4.0, 20000) > mg.temperature_rise(1.0, 20000) > 0
    n, dia = mg.awg_for_area(0.5e-6 * math.pi)
    assert 10 <= n <= 40 and math.pi * dia ** 2 / 4 >= 0.5e-6 * math.pi * 0.999


# ---------------------------------------------------------------- control blocks
def test_pr_controller_tracks_an_ac_reference():
    base = ("B1 SINE ref amp=1 freq=50\nB2 SUM err ref yd signs=+-\n{ctl}\nB4 LOWPASS y u fc=2000\nB5 DELAY yd y\nR1 a 0 1\nV1 a 0 DC 0\n.tran 20u 0.4\n")
    r = sim(base.format(ctl="B3 PR u err kp=0.5 kr=200 f0=50 fc=2"))
    t = np.array(r.t)
    assert np.abs(np.array(r.data["err"])[t > 0.3]).max() < 0.02
    p = sim(base.format(ctl="B3 GAIN u err k=0.5"))
    assert np.abs(np.array(p.data["err"])[t > 0.3]).max() > 0.6
    pr = netlist.parse("B3 PR u err kp=0.5 kr=200 f0=50 fc=2\nR1 a 0 1\nV1 a 0 DC 0\n.tran 1u 2u\n").circuit.blocks[0]
    num, den = pr.num, pr.den
    h50 = np.polyval(num, 2j * np.pi * 50) / np.polyval(den, 2j * np.pi * 50)
    assert abs(h50) == pytest.approx(0.5 + 200, rel=1e-6)                                                  # kp + kr at the resonance


def test_sogi_gives_a_quadrature_pair():
    r = sim("B1 SINE s amp=1 freq=50\nB2 SINE h amp=0.3 freq=250\nB3 SUM x s h\nB4 SOGI a b x f0=50\nR1 a 0 1\nV1 a 0 DC 0\n.tran 20u 0.3\n")
    t = np.array(r.t)
    m = t > 0.2
    a, b = np.array(r.data["a"])[m], np.array(r.data["b"])[m]
    assert np.max(np.abs(b + np.cos(2 * np.pi * 50 * t[m]))) < 0.05 and np.max(np.abs(a - np.sin(2 * np.pi * 50 * t[m]))) < 0.4
    assert abs(np.max(a) ** 2 + np.max(b) ** 2 - 2) < 0.3


def test_quantizer_levels():
    r = sim("B1 RAMP x slope=1 final=1\nB2 QUANT y x bits=3\nR1 a 0 1\nV1 a 0 DC 0\n.tran 0.01 1\n")
    levels = sorted(set(np.round(np.array(r.data["y"]), 6)))
    assert len(levels) == 8 and levels[1] == pytest.approx(1 / 7, abs=1e-5)
    with pytest.raises(ValueError):
        netlist.parse("B2 QUANT y x bits=0\n.tran 1u 2u\n")


# ---------------------------------------------------------------- server wizard and command line
def test_converter_wizard_endpoint():
    out = converter_design({"topology": "buck", "vin": "24", "vout": "12", "iout": "5", "fsw": "100k", "control": "auto"})
    assert out["ok"] and "buck: 24 V -> 12 V" in out["text"] and out["margins"]["pm"] > 50 and "compensator" in out and "inductor" in out["magnetics"]
    assert len(out["bode"]["freq"]) == len(out["bode"]["loop_db"]) and len(out["efficiency"]) == 5 and netlist.parse(out["netlist"]).tran
    json.dumps(out)
    assert "bode" not in converter_design({"topology": "llc", "vin": "400", "vout": "48", "iout": "4", "fsw": "100k"})
    httpd = make_server("127.0.0.1", 0)
    th = threading.Thread(target=httpd.serve_forever, daemon=True)
    th.start()
    try:
        req = urllib.request.Request(f"http://127.0.0.1:{httpd.server_address[1]}/api/converter", data=json.dumps({"topology": "boost", "vin": 12, "vout": 24, "iout": 2}).encode(),
                                     headers={"Content-Type": "application/json"})
        res = json.loads(urllib.request.urlopen(req, timeout=60).read())
        assert res["ok"] and res["duty"] > 0.5
        bad = json.loads(urllib.request.urlopen(urllib.request.Request(f"http://127.0.0.1:{httpd.server_address[1]}/api/converter",
                                                                       data=json.dumps({"topology": "buck", "vin": 5, "vout": 12, "iout": 1}).encode(),
                                                                       headers={"Content-Type": "application/json"}), timeout=60).read())
        assert not bad["ok"] and "buck" in bad["error"]
    finally:
        httpd.shutdown()
        httpd.server_close()


def test_cli_converter(capsys, tmp_path):
    from openpe.__main__ import main
    net, png = tmp_path / "c.net", tmp_path / "b.png"
    assert main(["converter", "boost", "--vin", "12", "--vout", "24", "--iout", "2", "--fsw", "50k", "--control", "auto", "--magnetics", "--efficiency",
                 "--netlist", str(net), "--bode", str(png)]) == 0
    out = capsys.readouterr().out
    assert "boost: 12 V -> 24 V" in out and "inductor:" in out and "efficiency estimate" in out and "compensator:" in out and net.exists() and png.exists()
    assert netlist.parse(net.read_text()).tran
    assert main(["converter", "buck", "--vin", "24", "--vout", "12", "--iout", "5", "--run"]) == 0 and "mean V(out) = 12" in capsys.readouterr().out
    assert main(["converter", "flyback", "--vin", "48", "--vout", "12", "--iout", "2", "--magnetics"]) == 0 and "flyback transformer" in capsys.readouterr().out
    assert main(["converter", "buck", "--vin", "5", "--vout", "12", "--iout", "1"]) == 2
    assert main(["converter", "llc", "--vin", "400", "--vout", "48", "--iout", "4", "--bode", str(png)]) == 2
