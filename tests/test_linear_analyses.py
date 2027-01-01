"""Transfer function, poles and zeros, DC sensitivity and Fourier tables."""
import math

import numpy as np
import pytest

import openpe as pe
from openpe.core import devices as dv
from openpe.core.waveforms import Sine
from openpe.formats.netlist import parse


def _rc():
    c = pe.Circuit()
    c.add(pe.VoltageSource("V1", "in", "0", 1.0), pe.Resistor("R1", "in", "out", 1e3), pe.Capacitor("C1", "out", "0", 1e-6), pe.Resistor("RL", "out", "0", 3e3))
    return c


def test_transfer_function_of_a_divider():
    tf = _rc().tf("out", "V1")
    assert tf.gain == pytest.approx(0.75) and tf.input_resistance == pytest.approx(4e3) and tf.output_resistance == pytest.approx(750.0)
    assert "gain 0.75" in tf.to_text()
    with pytest.raises(ValueError):
        _rc().tf("out", "VX")


def test_transfer_function_of_an_inverting_amplifier():
    c = pe.Circuit()
    c.add(pe.VoltageSource("V1", "in", "0", 0.1), pe.Resistor("RIN", "in", "inn", 1e3), pe.Resistor("RF", "inn", "out", 10e3))
    c.opamp("U1", "0", "inn", "out", gain=1e6)
    tf = c.tf("out", "V1")
    assert tf.gain == pytest.approx(-10.0, rel=1e-4) and tf.input_resistance == pytest.approx(1e3, rel=1e-3) and tf.output_resistance < 0.1


def test_poles_and_zeros_match_the_analytic_values():
    pz = _rc().pz("out", "V1")
    assert len(pz.poles) == 1 and pz.poles[0].real == pytest.approx(-1 / (1e-6 * 750.0)) and len(pz.zeros) == 0 and pz.stable
    assert pz.poles_hz[0].real == pytest.approx(pz.poles[0].real / (2 * math.pi)) and "stable" in pz.to_text()
    lead = pe.Circuit()
    lead.add(pe.VoltageSource("V1", "in", "0", 1.0), pe.Resistor("R1", "in", "out", 1e3), pe.Capacitor("C1", "in", "out", 1e-6), pe.Resistor("R2", "out", "0", 1e3))
    pz = lead.pz("out", "V1")
    assert pz.poles[0].real == pytest.approx(-2000.0, rel=1e-6) and pz.zeros[0].real == pytest.approx(-1000.0, rel=1e-6) and pz.dc_gain == pytest.approx(0.5)
    r, l, cap = 10.0, 1e-3, 1e-6                                         # series RLC, output across the capacitor
    rlc = pe.Circuit()
    rlc.add(pe.VoltageSource("V1", "in", "0", 1.0), pe.Resistor("R", "in", "a", r), pe.Inductor("L", "a", "out", l), pe.Capacitor("C", "out", "0", cap))
    pz = rlc.pz("out", "V1")
    disc = (r / (2 * l)) ** 2 - 1 / (l * cap)
    expected = sorted([-r / (2 * l) + np.sqrt(complex(disc)), -r / (2 * l) - np.sqrt(complex(disc))], key=lambda s: s.imag)
    got = sorted(pz.poles, key=lambda s: s.imag)
    assert len(pz.poles) == 2 and len(pz.zeros) == 0
    assert all(abs(g - e) < 1e-6 * abs(e) for g, e in zip(got, expected)) and pz.stable and pz.dc_gain == pytest.approx(1.0)


def test_pole_of_a_transistor_amplifier_and_unstable_detection():
    c = pe.Circuit()
    c.add(pe.VoltageSource("VCC", "vcc", "0", 12.0), pe.VoltageSource("VB", "b", "0", 0.62), pe.Resistor("RC", "vcc", "out", 2e3),
          pe.Capacitor("CL", "out", "0", 1e-9))
    c.add(dv.BJT("Q1", "out", "b", "0", "npn", is_=1e-14, bf=100, vaf=100.0))
    pz = c.pz("out", "VB")
    assert len(pz.poles) == 1 and pz.poles[0].real < 0 and pz.stable and pz.dc_gain < -10          # inverting gain stage, one pole at 1 / (CL (RC || ro))
    neg = pe.Circuit()                                                  # a negative resistance in parallel with a capacitor: right-half-plane pole
    neg.add(pe.VoltageSource("V1", "in", "0", 1.0), pe.Resistor("R1", "in", "out", 1e3), pe.Capacitor("C1", "out", "0", 1e-6),
            pe.VCCS("G1", "out", "0", "out", "0", -2e-3))
    assert not neg.pz("out", "V1").stable


def test_dc_sensitivity_of_a_divider():
    c = pe.Circuit()
    c.add(pe.VoltageSource("V1", "in", "0", 10.0), pe.Resistor("R1", "in", "out", 1e3), pe.Resistor("R2", "out", "0", 3e3))
    s = c.sens("out")
    v = 7.5
    assert s.value == pytest.approx(v)
    assert s.rows["V1"][2] == pytest.approx(1.0, rel=1e-3) and s.rows["R2"][1] == pytest.approx(10.0 * 1e3 / 4e3 ** 2, rel=1e-3)
    assert s.rows["R1"][1] == pytest.approx(-10.0 * 3e3 / 4e3 ** 2, rel=1e-3) and s.rows["R1"][2] == pytest.approx(-0.25, rel=1e-3)
    assert "R1" in s.to_text()


def test_fourier_table_recovers_harmonics():
    c = pe.Circuit()
    c.add(pe.VoltageSource("V1", "a", "0", Sine(1.0, 1000.0)), pe.VoltageSource("V3", "b", "a", Sine(0.2, 3000.0, 90.0)), pe.Resistor("R", "b", "0", 100.0))
    res = c.simulate(2e-6, 5e-3)
    dc, rows, thd = res.fourier("V(b)", 1000.0, n_harmonics=5, cycles=2)
    assert dc == pytest.approx(0.0, abs=1e-3) and rows[0][2] == pytest.approx(1.0, abs=2e-3) and rows[2][2] == pytest.approx(0.2, abs=2e-3)
    assert rows[1][2] < 1e-3 and rows[2][3] == pytest.approx(0.2, abs=2e-3) and thd == pytest.approx(0.2, abs=3e-3)
    assert rows[0][4] == pytest.approx(-90.0, abs=1.0)                      # a sine is -90 degrees against a cosine reference


def test_netlist_directives_and_cli(capsys, tmp_path):
    from openpe.cli import main
    text = "* lead\nV1 in 0 DC 1 AC 1\nR1 in out 1k\nC1 in out 1u\nR2 out 0 1k\n.tf V(out) V1\n.pz V(out) V1\n.sens V(out)\n.end\n"
    nl = parse(text)
    assert nl.tf().gain == pytest.approx(0.5) and nl.pz().zeros[0].real == pytest.approx(-1000.0, rel=1e-6) and "R1" in nl.sens().rows
    f = tmp_path / "lead.net"
    f.write_text(text)
    assert main(["run", str(f)]) == 0
    out = capsys.readouterr().out
    assert "transfer function" in out and "poles" in out and "DC sensitivity" in out


# ------------------------------------------------------------------------------------------ waveform measurements and nested sweeps
def _wave():
    from openpe.core.waveforms import Pulse
    c = pe.Circuit()
    c.add(pe.VoltageSource("V1", "a", "0", Pulse(0.0, 5.0, 0.0, 1e-7, 1e-7, 3e-4, 1e-3)), pe.Resistor("R", "a", "0", 1e3))
    return c.simulate(1e-6, 5e-3)


def test_waveform_measurements():
    from openpe.analysis.measures import measure
    res = _wave()
    assert measure(res, "freq V(a)") == pytest.approx(1000.0, rel=2e-3)
    assert measure(res, "period V(a)") == pytest.approx(1e-3, rel=2e-3)
    assert measure(res, "duty V(a)") == pytest.approx(0.3, abs=0.01)
    assert measure(res, "duty V(a) 4.9") == pytest.approx(0.3, abs=0.01)
    assert measure(res, "integ V(a)") == pytest.approx(5.0 * 3e-4 * 5, rel=0.02)
    assert measure(res, "cross V(a) 2.5 rise") == pytest.approx(5e-7, abs=1.1e-6)       # sampled every 1 us: the edge is interpolated within one step
    assert measure(res, "cross V(a) 2.5 fall") == pytest.approx(3.005e-4, abs=3e-6)
    assert measure(res, "cross V(a) 2.5 rise 3") == pytest.approx(2e-3, abs=3e-6)
    assert measure(res, "at V(a) 150u") == pytest.approx(5.0) and measure(res, "at V(a) 600u") == pytest.approx(0.0)
    assert 0.0 <= measure(res, "maxat V(a)") <= 3.1e-4
    with pytest.raises(ValueError):
        measure(res, "cross V(a) 7 rise")
    with pytest.raises(ValueError):
        measure(res, "cross V(a)")
    from openpe.core.waveforms import DC
    flat = pe.Circuit()
    flat.add(pe.VoltageSource("V1", "a", "0", DC(1.0)), pe.Resistor("R", "a", "0", 1.0))
    with pytest.raises(ValueError):
        measure(flat.simulate(1e-5, 1e-3), "freq V(a) 0.5")


def test_nested_dc_sweep_of_a_mosfet_family():
    from openpe.core.results import Sweep2D
    c = pe.Circuit()
    c.add(pe.VoltageSource("VDD", "d", "0", 5.0), pe.VoltageSource("VG", "g", "0", 2.0))
    c.add(dv.MOSFET("M1", "d", "g", "0", "nmos", vto=1.0, kp=2e-4))
    s = c.dc2("VG", [1.0, 2.0, 3.0], "VDD", [0.0, 1.0, 2.0, 5.0])
    assert isinstance(s, Sweep2D) and s["I(M1)"].shape == (3, 4) and s.xname == "VG" and s.yname == "VDD"
    assert s["I(M1)"][2, 3] == pytest.approx(0.5 * 2e-4 * 4.0, rel=1e-3)                    # saturation: 0.5 beta (Vgs - Vth)^2
    assert s["I(M1)"][0].max() == pytest.approx(0.0, abs=1e-9)                              # Vgs = Vth: cut-off
    assert s.curve("I(M1)", 2.0)[1] == pytest.approx(2e-4 * (1.0 * 1.0 - 0.5), rel=1e-3)    # triode at Vds = 1, Vov = 1
    assert "V(g)" in s.names and s["g"].shape == (3, 4)
    nl = parse("* family\nVDD d 0 5\nVG g 0 2\nM1 d g 0 nmos vto=1 kp=2e-4\n.dc VG 1 3 1 VDD 0 5 1\n.end\n")
    assert nl.dc()["I(M1)"].shape == (3, 6)


# ------------------------------------------------------------------------------------------ loop gain (Middlebrook / Tian)
def _loop(open_loop_probe=True):
    """Amplifier with 2 kohm output resistance driving a loaded feedback divider with a speed-up capacitor: mismatched impedances at any break."""
    c = pe.Circuit()
    c.add(pe.VoltageSource("VIN", "in", "0", 0.0), pe.VCVS("E1", "ei", "0", "in", "fb", 100.0), pe.Resistor("RO", "ei", "o", 2e3), pe.Resistor("RL", "o", "0", 5e3))
    c.add(pe.VoltageSource("VZ", "x", "o", 0.0), pe.Resistor("R1", "x", "fb", 10e3), pe.Capacitor("CF", "x", "fb", 100e-12), pe.Resistor("R2", "fb", "0", 1e3))
    return c


def _return_ratio(f):
    """Bode's return ratio of the controlled source, the exact reference: replace it by a test source and read the control voltage."""
    c = pe.Circuit()
    c.add(pe.VoltageSource("VT", "ei", "0", 0.0, ac=1.0), pe.Resistor("RO", "ei", "o", 2e3), pe.Resistor("RL", "o", "0", 5e3), pe.Resistor("R1", "o", "fb", 10e3),
          pe.Capacitor("CF", "o", "fb", 100e-12), pe.Resistor("R2", "fb", "0", 1e3))
    v = c.ac([f], source="VT")["V(fb)"][0]
    return -100.0 * (0.0 - v)


def test_loop_gain_matches_the_return_ratio_despite_mismatched_impedances():
    freqs = [1e2, 1e4, 1e5, 1e6]
    lg = _loop().loop_gain("VZ", freqs)
    for f, t in zip(freqs, lg.T):
        assert t == pytest.approx(_return_ratio(f), rel=1e-6)
    assert abs(lg.Tv[0] - lg.T[0]) > 0.5                                            # the single voltage injection alone is wrong here: that is why two are needed
    assert lg.T[0].real > 0                                                           # negative feedback: positive loop gain at low frequency
    rev = pe.Circuit()                                                               # same loop with the source written the other way round
    rev.add(*[e for e in _loop().elements if e.name != "VZ"])
    rev.add(pe.VoltageSource("VZ", "o", "x", 0.0))
    assert rev.loop_gain("VZ", freqs, reverse=True).T == pytest.approx(lg.T, rel=1e-6)


def test_loop_gain_margins_of_a_two_pole_loop():
    c = pe.Circuit()
    c.add(pe.VoltageSource("VIN", "in", "0", 0.0), pe.VCVS("E1", "e1", "0", "in", "fb", 1e4), pe.Resistor("R1", "e1", "a", 1e3), pe.Capacitor("C1", "a", "0", 1.59e-6),
          pe.VCVS("E2", "e2", "0", "a", "0", 1.0), pe.Resistor("R2", "e2", "b", 1e3), pe.Capacitor("C2", "b", "0", 1.59e-9), pe.VoltageSource("VZ", "fb", "b", 0.0))
    lg = c.loop_gain("VZ", np.logspace(0, 7, 400))
    f1, f2, a0 = 100.0, 1e5, 1e4
    fc = lg.crossover()
    expect = np.sqrt(a0 ** 2 / ((1 + (fc / f1) ** 2) * (1 + (fc / f2) ** 2)))
    assert expect == pytest.approx(1.0, rel=0.02)                                    # the reported crossover is where the analytic |T| is 1
    assert lg.phase_margin() == pytest.approx(180 - np.degrees(np.arctan(fc / f1) + np.arctan(fc / f2)), abs=0.5)
    assert 10 < lg.phase_margin() < 25 and lg.mag_db[0] == pytest.approx(80.0, abs=0.1)
    assert lg.gain_margin() is None or lg.gain_margin() > 0
    assert "phase margin" in lg.to_text()


def test_loop_gain_errors_and_netlist_directive(capsys, tmp_path):
    from openpe.cli import main
    with pytest.raises(ValueError):
        _loop().loop_gain("R1", [1e3])
    text = ("* loop\nVIN in 0 0\nE1 ei 0 in fb 100\nRO ei o 2k\nRL o 0 5k\nVZ x o 0\nR1 x fb 10k\nC1 x fb 100p\nR2 fb 0 1k\n.stab VZ dec 10 10 1meg\n.end\n")
    nl = parse(text)
    assert nl.stab().T[0].real == pytest.approx(5.747, rel=1e-3)
    f = tmp_path / "loop.net"
    f.write_text(text)
    assert main(["run", str(f)]) == 0
    assert "loop gain" in capsys.readouterr().out


# ------------------------------------------------------------------------------------------ impedance, root locus, group delay
def test_driving_point_impedance_of_resonant_networks():
    f = np.logspace(3, 7, 800)
    series = pe.Circuit()
    series.add(pe.Resistor("R", "a", "b", 1.0), pe.Inductor("L", "b", "c", 1e-6), pe.Capacitor("C", "c", "0", 1e-6), pe.Resistor("RP", "a", "0", 1e6))
    z = series.zin("a", f)
    f0 = 1 / (2 * math.pi * math.sqrt(1e-6 * 1e-6))
    res = z.resonances()
    assert len(res) == 1 and res[0][2] == "series" and res[0][0] == pytest.approx(f0, rel=0.01) and res[0][1] == pytest.approx(1.0, rel=0.01)
    assert z.mag[0] == pytest.approx(1 / (2 * math.pi * 1e3 * 1e-6), rel=0.02) and z.phase_deg[0] < -80 and z.phase_deg[-1] > 80
    tank = pe.Circuit()
    tank.add(pe.Inductor("L", "a", "m", 1e-6), pe.Resistor("R", "m", "0", 0.5), pe.Capacitor("C", "a", "0", 1e-6))
    t = tank.zin("a", f)
    peak = [r for r in t.resonances() if r[2] == "parallel"]
    assert len(peak) == 1 and peak[0][1] == pytest.approx(1e-6 / (0.5 * 1e-6), rel=0.2)         # |Z| at anti-resonance about L / (R C)
    assert "parallel resonance" in t.to_text()
    shorted = pe.Circuit()
    shorted.add(pe.VoltageSource("V1", "a", "0", 1.0), pe.Resistor("R", "a", "0", 10.0))
    assert shorted.zin("a", [1e3]).mag[0] < 1e-6                                                # an ideal source is a short at AC
    two = pe.Circuit()
    two.add(pe.Resistor("R", "a", "b", 5.0), pe.Resistor("R2", "b", "0", 5.0))
    assert two.zin("a", [1e3], n="b").mag[0] == pytest.approx(5.0, rel=1e-6)
    with pytest.raises(ValueError):
        series.zin("0", [1e3])


def test_root_locus_follows_damping_and_finds_the_stability_boundary():
    rlc = pe.Circuit()
    rlc.add(pe.VoltageSource("V1", "in", "0", 1.0), pe.Resistor("R", "in", "a", 10.0), pe.Inductor("L", "a", "out", 1e-3), pe.Capacitor("C", "out", "0", 1e-6))
    lo = rlc.root_locus("out", "V1", "R", [1.0, 10.0, 100.0])
    assert np.all(lo.poles[0].real == pytest.approx(-500.0)) and np.all(lo.poles[1].real == pytest.approx(-5000.0))
    assert abs(lo.poles[0].imag).max() > abs(lo.poles[2].imag).max() or len(lo.poles[2]) == 2 and abs(lo.poles[2].imag).max() == 0.0     # more resistance, more damping
    assert lo.stable_range() == (1.0, 100.0) and lo.stability_boundary() is None
    sweep = np.linspace(0.5e-3, 1.5e-3, 11)
    loc = pe.Circuit()                                           # R and C with a swept conductance: unstable when it goes below -1/R
    loc.add(pe.VoltageSource("V1", "in", "0", 1.0), pe.Resistor("R1", "in", "out", 1e3), pe.Capacitor("C1", "out", "0", 1e-6), pe.Resistor("RN", "out", "0", 1e9),
            pe.VCCS("G1", "out", "0", "out", "0", 0.0))
    lg = loc.root_locus("out", "V1", "G1.gm", -sweep)
    assert lg.stability_boundary() == pytest.approx(-1e-3, rel=0.05) and lg.stable_range()[0] == pytest.approx(-0.9e-3, abs=2e-4)


def test_group_delay_of_an_rc_filter():
    c = pe.Circuit()
    c.add(pe.VoltageSource("V1", "in", "0", 0.0), pe.Resistor("R", "in", "out", 1e3), pe.Capacitor("C", "out", "0", 1e-6))
    f = np.logspace(0, 4, 100)
    a = c.ac(f, source="V1")
    gd = a.group_delay("out")
    assert gd[0] == pytest.approx(1e-3, rel=0.01)                                              # tau = RC at low frequency
    assert gd[-1] < 1e-5 and np.all(np.diff(gd) < 1e-9)                                        # falls with frequency
    expect = 1e-3 / (1 + (2 * math.pi * f * 1e-3) ** 2)
    assert gd == pytest.approx(expect, rel=0.05, abs=1e-7)


def test_zin_netlist_directive(capsys, tmp_path):
    from openpe.cli import main
    text = "* tank\nL1 a m 1u\nR1 m 0 0.5\nC1 a 0 1u\n.zin V(a) dec 50 1k 10meg\n.end\n"
    assert any(r[2] == "parallel" for r in parse(text).zin().resonances())
    f = tmp_path / "tank.net"
    f.write_text(text)
    assert main(["run", str(f)]) == 0 and "impedance between a and 0" in capsys.readouterr().out


# ------------------------------------------------------------------------------------------ .mc, .worst and .ic directives
_MC = ("* divider\nV1 in 0 10\nR1 in out 1k\nR2 out 0 3k\nC1 out 0 1u\n.tran 10u 20m\n.window 5m\n"
       ".mc 40 mean V(out) R1=1% R2=1% seed=3 limits=7.4,7.6\n.worst mean V(out) R1=1% R2=1%\n.end\n")


def test_monte_carlo_and_worst_case_directives(capsys, tmp_path):
    from openpe.cli import main
    nl = parse(_MC)
    mc = nl.mc()
    assert len(mc.values) == 40 and mc.nominal == pytest.approx(7.5, abs=1e-3) and mc.yield_fraction == 1.0
    assert 0.003 < mc.values.std() < 0.03 and mc.values.mean() == pytest.approx(7.5, abs=0.01)
    assert np.allclose(parse(_MC).mc().values, mc.values)                                 # seeded: reproducible
    wc = nl.worst()
    assert wc.nominal == pytest.approx(7.5, abs=1e-3) and wc.low == pytest.approx(7.5 * (1 - 0.0053), abs=0.01) and wc.high == pytest.approx(7.5 * (1 + 0.0053), abs=0.01)
    f = tmp_path / "mc.net"
    f.write_text(_MC)
    assert main(["run", str(f)]) == 0
    out = capsys.readouterr().out
    assert "Monte Carlo, 40 runs" in out and "worst case" in out
    for bad in (".mc mean V(out) R1=1%", ".mc 10 mean V(out)"):
        with pytest.raises(ValueError):
            parse("V1 a 0 1\nR1 a 0 1\n.tran 1u 1m\n" + bad + "\n")
    with pytest.raises(ValueError, match="measurement kind"):                                                  # a transient needs 'kind signal', found out when it runs
        parse("V1 a 0 1\nR1 a 0 1\n.tran 1u 1m\n.worst mean R1=1%\n.end\n").worst()


def test_initial_condition_directive():
    nl = parse("* rc decay\nR1 out 0 1k\nC1 out 0 1u\n.ic V(out)=2\n.tran 10u 5m init=ic\n.end\n")
    res = nl.run()
    assert res["V(out)"][1] == pytest.approx(2.0 * math.exp(-10e-6 / 1e-3), abs=0.05) and res["V(out)"][-1] < 0.02
    assert not nl.warnings
    bad = parse("* nothing to charge\nR1 out 0 1k\nR2 out 0 1k\n.ic V(out)=2\n.tran 10u 1m\n.end\n")
    assert any(".ic" in w for w in bad.warnings)


# ------------------------------------------------------------------------------------------ network parameters and Touchstone
def test_network_parameters_of_one_and_two_ports(tmp_path):
    r = pe.Circuit()
    r.add(pe.Resistor("R", "a", "0", 100.0))
    s1 = r.sparams(["a"], [1e3, 1e6])
    assert s1.s[0, 0, 0] == pytest.approx(1 / 3) and s1.z[0, 0, 0] == pytest.approx(100.0) and s1.y[0, 0, 0] == pytest.approx(0.01)
    assert s1.return_loss_db()[0] == pytest.approx(-20 * math.log10(1 / 3)) and s1.vswr()[0] == pytest.approx(2.0)
    lossless = pe.Circuit()
    lossless.add(pe.Capacitor("C", "a", "0", 1e-9), pe.Inductor("L", "a", "b", 1e-6), pe.Capacitor("C2", "b", "0", 1e-9))
    s = lossless.sparams([("a", "0")], np.logspace(4, 7, 20))
    assert np.allclose(np.abs(s.s[:, 0, 0]), 1.0, atol=1e-6)                       # a lossless one-port reflects everything
    pad = pe.Circuit()                                                              # matched 6 dB pi attenuator in a 50 ohm system
    pad.add(pe.Resistor("RA", "a", "0", 150.48), pe.Resistor("RB", "a", "b", 37.35), pe.Resistor("RC", "b", "0", 150.48))
    s2 = pad.sparams(["a", "b"], [1e6])
    assert abs(s2.s[0, 0, 0]) < 1e-3 and s2.s_db(2, 1)[0] == pytest.approx(-6.0, abs=0.01) and s2.s[0, 0, 1] == pytest.approx(s2.s[0, 1, 0])
    assert s2.is_passive() and s2.s_phase_deg(2, 1)[0] == pytest.approx(0.0, abs=1e-6)
    filt = pe.Circuit()
    filt.add(pe.Resistor("R", "a", "b", 50.0), pe.Capacitor("C", "b", "0", 1e-9))
    s3 = filt.sparams(["a", "b"], np.logspace(3, 8, 60))
    assert s3.is_passive() and s3.s_db(2, 1)[0] > -7.0 and s3.s_db(2, 1)[-1] < s3.s_db(2, 1)[0] - 10                # a low-pass: falls with frequency
    with pytest.raises(ValueError):
        pad.sparams(["0"], [1e3])
    f = tmp_path / "pad.s2p"
    pad.sparams(["a", "b"], [1e6, 2e6]).to_touchstone(str(f), "ma")
    lines = [ln for ln in f.read_text().splitlines() if not ln.startswith("!")]
    assert lines[0] == "# HZ S MA R 50" and len(lines) == 3
    row = [float(x) for x in lines[1].split()]
    assert row[0] == 1e6 and row[3] == pytest.approx(0.5012, abs=1e-3) and row[5] == pytest.approx(0.5012, abs=1e-3)       # S21 then S12 in the file order


def test_sparameter_netlist_directive(capsys, tmp_path):
    from openpe.cli import main
    out = tmp_path / "pad.s2p"
    text = f"* pad\nRA a 0 150.48\nRB a b 37.35\nRC b 0 150.48\n.sp dec 5 1k 1meg z0=50 P(a) P(b) file={out}\n.end\n"
    r = parse(text).sp()
    assert r.s_db(2, 1)[0] == pytest.approx(-6.0, abs=0.01) and out.exists()
    f = tmp_path / "pad.net"
    f.write_text(text)
    assert main(["run", str(f)]) == 0
    assert "2-port network parameters" in capsys.readouterr().out
    with pytest.raises(ValueError):
        parse("R1 a 0 1\n.sp dec 5 1k 1meg\n")


def test_csv_exports_and_plots_run(tmp_path):
    z = _rc().zin("out", np.logspace(2, 5, 20))
    z.to_csv(str(tmp_path / "z.csv"))
    assert (tmp_path / "z.csv").read_text().splitlines()[0] == "freq_hz,re_ohm,im_ohm,mag_ohm,phase_deg" and len((tmp_path / "z.csv").read_text().splitlines()) == 21
    lg = _loop().loop_gain("VZ", np.logspace(2, 6, 20))
    lg.to_csv(str(tmp_path / "t.csv"))
    assert (tmp_path / "t.csv").read_text().splitlines()[0] == "freq_hz,mag_db,phase_deg"
    z.plot(save=str(tmp_path / "z.png"))
    lg.plot(save=str(tmp_path / "t.png"))
    c = pe.Circuit()
    c.add(pe.VoltageSource("VDD", "d", "0", 5.0), pe.VoltageSource("VG", "g", "0", 2.0))
    c.add(dv.MOSFET("M1", "d", "g", "0", "nmos", vto=1.0, kp=2e-4))
    c.dc2("VG", [1.5, 2.5], "VDD", [0.0, 1.0, 5.0]).plot("I(M1)", save=str(tmp_path / "f.png"))
    sp = pe.Circuit()
    sp.add(pe.Resistor("R", "a", "0", 100.0))
    sp.sparams(["a"], [1e3, 1e4]).plot(save=str(tmp_path / "s.png"))
    assert all((tmp_path / n).stat().st_size > 1000 for n in ("z.png", "t.png", "f.png", "s.png"))


# ------------------------------------------------------------------------------------------ stop conditions
def test_stop_conditions_end_the_run_at_the_trip_point(capsys, tmp_path):
    from openpe.cli import main
    c = pe.Circuit()
    c.add(pe.VoltageSource("V1", "in", "0", 10.0), pe.Resistor("R1", "in", "out", 1e3), pe.Capacitor("C1", "out", "0", 1e-6))
    full = c.simulate(10e-6, 20e-3)
    assert full.stopped is None
    r = c.simulate(10e-6, 20e-3, stop_when="V(out) > 6.0")
    t_trip = -1e-3 * math.log(1 - 0.6)
    assert r.stopped["signal"] == "V(out)" and r.stopped["time"] == pytest.approx(t_trip, abs=1.5e-5) and r.t[-1] == r.stopped["time"]
    assert r["V(out)"][-1] > 6.0 > r["V(out)"][-2] and len(r.t) < len(full.t) // 10
    assert c.simulate(10e-6, 20e-3, stop_when=[("V(out)", ">", 99.0)]).stopped is None            # never reached: runs to the end
    low = c.simulate(10e-6, 20e-3, stop_when=("I(R1)", "<", 2e-3))                                 # a probe, falling through a level
    assert low.stopped["signal"] == "I(R1)" and low.stopped["value"] < 2e-3
    either = c.simulate(10e-6, 20e-3, stop_when=["V(out) > 9", "V(out) > 2"])                      # several conditions: the first to hold wins
    assert either.stopped["level"] == 2.0
    for bad in ("V(out) = 3", "V(out) >", ("V(out)", "~", 1.0)):
        with pytest.raises(ValueError):
            c.simulate(10e-6, 1e-3, stop_when=bad)
    with pytest.raises(ValueError):
        c.simulate(10e-6, 1e-3, stop_when="V(nowhere) > 1")
    f = tmp_path / "trip.net"
    f.write_text("* trip\nV1 in 0 10\nR1 in out 1k\nC1 out 0 1u\n.tran 10u 20m\n.stop V(out) > 6.0\n.end\n")
    assert parse(f.read_text()).run().stopped["step"] == 92
    assert main(["run", str(f)]) == 0 and "stopped at t = 0.00092" in capsys.readouterr().out


# ------------------------------------------------------------------------------------------ temperature
def test_temperature_dependence_of_devices():
    def vf(temp):
        c = pe.Circuit()
        c.add(pe.VoltageSource("V1", "in", "0", 5.0), pe.Resistor("R1", "in", "d", 1e3), pe.PNDiode("D1", "d", "0", is_=1e-14))
        return c.set_temperature(temp).op()["V(d)"]
    slope = (vf(85.0) - vf(-15.0)) / 100.0
    assert vf(27.0) == pytest.approx(0.693, abs=0.005) and -2.4e-3 < slope < -1.6e-3                  # the familiar -2 mV/K
    r = pe.Circuit()
    r.add(pe.VoltageSource("V1", "a", "0", 1.0), pe.Resistor("R1", "a", "0", 100.0, tc1=4e-3, tc2=1e-6))
    r.set_temperature(127.0)
    assert r.elements[1].r == pytest.approx(100.0 * (1 + 4e-3 * 100 + 1e-6 * 100 ** 2))
    r.set_temperature(27.0)
    assert r.elements[1].r == pytest.approx(100.0)                                                       # re-derived from the nominal value: no drift
    r.set_temperature(-20.0)
    r.set_temperature(27.0)
    assert r.elements[1].r == pytest.approx(100.0)
    q = pe.Circuit()
    q.add(pe.VoltageSource("VCC", "vcc", "0", 5.0), pe.CurrentSource("IB", "0", "b", 10e-6), pe.Resistor("RC", "vcc", "c", 100.0))
    q.add(dv.BJT("Q1", "c", "b", "0", "npn", is_=1e-14, bf=100))
    vbe = lambda t: q.copy().set_temperature(t).op()["V(b)"]
    assert -2.6e-3 < (vbe(85.0) - vbe(25.0)) / 60.0 < -1.4e-3
    m = pe.Circuit()
    m.add(pe.VoltageSource("VDD", "d", "0", 5.0), pe.VoltageSource("VG", "g", "0", 3.0))
    m.add(dv.MOSFET("M1", "d", "g", "0", "nmos", vto=1.0, kp=2e-4))
    i_hot, i_cold = (m.copy().set_temperature(t).op()["I(M1)"] for t in (125.0, -40.0))
    assert i_hot < i_cold * 1.2 and i_hot > 0                                                            # strong inversion: mobility loss beats the threshold drop
    low = pe.Circuit()
    low.add(pe.VoltageSource("VDD", "d", "0", 5.0), pe.VoltageSource("VG", "g", "0", 1.05))
    low.add(dv.MOSFET("M1", "d", "g", "0", "nmos", vto=1.0, kp=2e-4))
    assert low.copy().set_temperature(125.0).op()["I(M1)"] > 1e4 * low.copy().set_temperature(-40.0).op()["I(M1)"]    # near threshold the falling Vth wins: the cold device is cut off
    bad = pe.Circuit()
    bad.add(pe.Resistor("R", "a", "0", 1.0, tc1=-0.02))
    with pytest.raises(ValueError):
        bad.set_temperature(127.0)


def test_temp_directive_and_step_over_temperature():
    base = "* d\nV1 in 0 5\nR1 in d 1k\nD1 d 0 DM\n.model DM D(IS=1e-14 N=1)\n{extra}\n.op\n.end\n"
    cold = parse(base.format(extra=".temp -20")).op()["V(d)"]
    hot = parse(base.format(extra=".temp 100")).op()["V(d)"]
    assert cold > parse(base.format(extra=".temp 27")).op()["V(d)"] > hot
    assert parse(base.format(extra="")).op()["V(d)"] == pytest.approx(parse(base.format(extra=".temp 27")).op()["V(d)"])
    text = "* d\n.param T=27\nV1 in 0 5\nR1 in d 1k\nD1 d 0 DM\n.model DM D(IS=1e-14 N=1)\n.temp {T}\n.step param T list -20 27 100\n.tran 1u 10u\n.end\n"
    runs = parse(text).run_steps()
    v = {k: r["V(d)"][-1] for k, r in runs.items()}
    assert v[-20.0] > v[27.0] > v[100.0]


# ------------------------------------------------------------------------------------------ .options
def test_options_are_applied_to_every_analysis():
    float_node = "* float\nV1 a 0 1\nR1 a b 1k\n{opt}\n.op\n.tran 1u 5u\n.end\n"
    assert parse(float_node.format(opt="")).op()["V(b)"] == pytest.approx(1.0, abs=1e-6)
    nl = parse(float_node.format(opt=".options gmin=1e-3"))
    assert nl.sim_opts == {"gmin": 1e-3} and nl.op()["V(b)"] == pytest.approx(0.5, abs=1e-3)               # the conductance to ground now matters
    assert nl.run()["V(b)"][-1] == pytest.approx(0.5, abs=1e-3)
    nl = parse("* o\nV1 a 0 1\nR1 a 0 1k\n.options reltol=1e-6 abstol=1n vntol=1u itl4=200 method=gear tnom=25 temp=60 foo=1 bar\n.tran 1u 5u method=trap\n.end\n")
    assert nl.sim_opts == {"reltol": 1e-6, "abstol": 1e-9, "vntol": 1e-6, "nr_max": 200, "method": "be"}
    assert any("gear" in w for w in nl.warnings) and any("foo=1 bar" in w for w in nl.warnings)
    assert nl.circuit.temp_c == 60.0
    assert nl.tran["method"] == "trap"                                                                      # an explicit .tran setting beats .options
    assert nl.run() is not None
    nl2 = parse("* tnom\nV1 a 0 1\nR1 a 0 100 tc1=0.01\n.options tnom=50 temp=60\n.op\n.end\n")
    assert nl2.circuit.elements[1].r == pytest.approx(100.0 * (1 + 0.01 * 10))                              # tnom shifts the reference temperature
    # the other analyses accept the options too
    full = parse("* lead\nV1 in 0 DC 1 AC 1\nR1 in out 1k\nC1 in out 1u\nR2 out 0 1k\n.options reltol=1e-5 gmin=1e-13\n.tf V(out) V1\n.pz V(out) V1\n.sens V(out)\n.zin V(out) dec 5 10 1k\n.end\n")
    assert full.tf().gain == pytest.approx(0.5) and len(full.pz().poles) == 1 and "R1" in full.sens().rows and len(full.zin().freq) > 5
    with pytest.raises(ValueError):
        parse("* bad\nR1 a 0 1\n.options reltol=abc\n.end\n")


# ------------------------------------------------------------------------------------------ .step sweeps from the command line
_STEP = ("* rc step\n.param RV=1k\nV1 in 0 PULSE(0 5 0 1n 1n 1 2)\nR1 in out {RV}\nC1 out 0 1u\n.step param RV list 500 1k 2k\n.tran 10u 5m\n"
         ".measure cross V(out) 2.5 rise\n.measure final V(out)\n.end\n")


def test_step_table_and_parallel_runs_agree(tmp_path, capsys):
    from openpe.cli import main
    header, rows, runs = parse(_STEP).step_table()
    assert header == ["RV", "cross V(out) 2.5 rise", "final V(out)"] and [r[0] for r in rows] == [500.0, 1000.0, 2000.0]
    for r in rows:
        assert r[1] == pytest.approx(r[0] * 1e-6 * math.log(2), rel=0.02)                              # time to reach half the step: R C ln 2
    _, par, _ = parse(_STEP).step_table(workers=3)
    assert [r[0] for r in par] == [r[0] for r in rows] and np.allclose([r[1:] for r in par], [r[1:] for r in rows])
    f = tmp_path / "step.net"
    f.write_text(_STEP)
    assert main(["run", str(f), "--workers", "2", "--csv", str(tmp_path / "t.csv"), "--plot", str(tmp_path / "p.png")]) == 0
    out = capsys.readouterr().out
    assert "3 .step points" in out and "cross V(out) 2.5 rise" in out
    assert (tmp_path / "t.csv").read_text().splitlines()[0] == "RV,cross V(out) 2.5 rise,final V(out)" and (tmp_path / "p.png").stat().st_size > 1000


def test_two_step_lines_make_a_cartesian_product():
    text = ("* two\n.param RV=1k\n.param CV=1u\nV1 in 0 5\nR1 in out {RV}\nC1 out 0 {CV}\n.step param RV list 1k 2k\n.step param CV list 1u 2u 3u\n.tran 10u 1m\n"
            ".measure final V(out)\n.end\n")
    header, rows, runs = parse(text).step_table()
    assert len(rows) == 6 and header[0] == "RV x CV" and rows[0][0] == (1000.0, 1e-6) and rows[-1][0] == (2000.0, 3e-6)
    assert rows[0][1] < rows[1][1] or rows[0][1] > rows[1][1]
    no_measure = parse("* n\n.param RV=1k\nV1 in 0 5\nR1 in out {RV}\nC1 out 0 1u\n.step param RV list 1k 2k\n.tran 10u 1m\n.end\n").step_table()
    assert no_measure[0] == ["RV"]


# ------------------------------------------------------------------------------------------ diode charge storage
_RR = ("* reverse recovery\nV1 in 0 PULSE(10 -10 20u 5n 5n 40u 100u)\nR1 in d 100\nD1 d 0 DM\n.model DM D(IS=1e-14 N=1 TT={tt})\n.tran 2n 30u\n.end\n")


def test_diode_reverse_recovery_storage_time():
    from openpe.analysis.measures import measure

    def storage(tt):
        r = parse(_RR.format(tt=tt)).run()
        return measure(r, "cross V(d) 0 fall") - 20.0025e-6, r
    t0, r0 = storage("0")
    t1, r1 = storage("200n")
    t2, _ = storage("50n")
    i_f, i_r = (10 - 0.65) / 100, (10 + 0.65) / 100
    assert t0 < 5e-9 and r0["I(D1)"].min() > -1e-6                                                   # no stored charge: the current stops at once
    assert t1 == pytest.approx(200e-9 * math.log(1 + i_f / i_r), rel=0.12)                           # ts = tt ln(1 + If / Ir)
    assert t1 > 3.5 * t2 > 0 and r1["I(D1)"].min() == pytest.approx(-i_r, rel=0.1)                   # the reverse current flows until the charge is gone
    assert r1["I(D1)"][0] == pytest.approx(0.0, abs=1e-6)


def test_depletion_capacitance_charge_and_small_signal():
    d = dv.PNDiode("D1", "a", "0", cjo=2e-12, vj=0.7, m=0.5, fc=0.5)
    for v in (-10.0, -1.0, 0.0, 0.3, 0.349, 0.351, 0.6):                                            # capacitance is the derivative of the charge, continuous at fc * vj
        h = 1e-6
        assert (d._depletion(v + h)[0] - d._depletion(v - h)[0]) / (2 * h) == pytest.approx(d._depletion(v)[1], rel=1e-4)
    assert d._depletion(0.0)[1] == pytest.approx(2e-12) and d._depletion(-10.0)[1] < 0.3 * 2e-12 and d._depletion(0.349)[1] == pytest.approx(d._depletion(0.351)[1], rel=0.02)
    c = pe.Circuit()                                                                                  # reverse-biased varactor: cutoff of an RC with the bias-dependent C
    c.add(pe.VoltageSource("VS", "s", "0", -4.0, ac=1.0), pe.Resistor("RS", "s", "d", 1e3))               # -4 V of reverse bias through the source resistor
    c.add(dv.PNDiode("D1", "d", "0", cjo=2e-12, vj=0.7, m=0.5))
    a = c.ac(np.logspace(5, 9, 80), source="VS")
    f3 = a.bandwidth("V(d)")
    expect_c = 2e-12 / math.sqrt(1 + 4.0 / 0.7)
    assert f3 == pytest.approx(1 / (2 * math.pi * 1e3 * expect_c), rel=0.15)
    td = pe.Circuit()                                                                                 # diffusion capacitance tt * g adds to the small-signal admittance
    td.add(pe.VoltageSource("VS", "s", "0", 0.7, ac=1.0), dv.PNDiode("D1", "s", "0", tt=1e-9))
    y = td.ac([1e6], source="VS")["I(VS)"][0]
    assert abs(y.imag) == pytest.approx(2 * math.pi * 1e6 * 1e-9 * abs(y.real), rel=0.01)
    nl = parse("* m\nV1 a 0 1\nR1 a d 1k\nD1 d 0 DM\n.model DM D(IS=1e-14 TT=5n CJO=3p VJ=0.8 M=0.4 FC=0.6)\n.op\n.end\n")
    dd = nl.circuit.elements[-1]
    assert (dd.tt, dd.cjo, dd.vj, dd.m, dd.fc) == (5e-9, 3e-12, 0.8, 0.4, 0.6)


# ------------------------------------------------------------------------------------------ BJT charge storage
def _bjt_ac(**kw):
    c = pe.Circuit()
    c.add(pe.VoltageSource("VC", "c", "0", 5.0), pe.CurrentSource("IB", "0", "b", 10e-6, ac=1.0))
    c.add(dv.BJT("Q1", "c", "b", "0", "npn", is_=1e-14, bf=100, **kw))
    return c


def test_bjt_transit_time_sets_the_current_gain_rolloff():
    f = np.array([1e6, 2e7, 2e8])
    h0 = np.abs(_bjt_ac().ac(f, source="IB")["I(VC)"])
    assert np.allclose(h0, 100.0, rtol=1e-4)                                                           # no charge storage: flat current gain
    h = np.abs(_bjt_ac(tf=1e-9).ac(f, source="IB")["I(VC)"])
    ft = 1 / (2 * math.pi * 1e-9)
    assert h[0] == pytest.approx(100 / math.sqrt(1 + (f[0] * 100 * 1e-9 * 2 * math.pi) ** 2), rel=0.02)    # beta corner at 1 / (2 pi beta tf)
    assert h[1] == pytest.approx(ft / f[1], rel=0.05) and h[2] == pytest.approx(ft / f[2], rel=0.05)      # |h21| = fT / f well above the corner
    dep = np.abs(_bjt_ac(cje=2e-12, vje=0.75).ac(f, source="IB")["I(VC)"])
    assert dep[1] < 100 * 0.8 and dep[2] < dep[1]                                                      # voltage-dependent base-emitter capacitance also rolls the gain off
    lin = np.abs(_bjt_ac(cje=2e-12).ac(f, source="IB")["I(VC)"])
    assert lin[2] < dep[2] * 3 and lin[2] > 0                                                          # the linear capacitor remains available (no vje given)


def test_bjt_transit_time_in_the_transient():
    from openpe.core.waveforms import Pulse
    c = pe.Circuit()
    c.add(pe.VoltageSource("VC", "c", "0", 5.0), pe.CurrentSource("IB", "0", "b", Pulse(10e-6, 11e-6, 1e-6, 1e-9, 1e-9, 1.0, 2.0)))
    c.add(dv.BJT("Q1", "c", "b", "0", "npn", is_=1e-14, bf=100, tf=1e-9))
    r = c.simulate(1e-9, 1e-6 + 600e-9)
    ic = -np.asarray(r["I(VC)"])
    base, final = ic[900], ic[-1]
    t = r.t
    k63 = np.argmax(ic > base + 0.632 * (final - base))
    assert (t[k63] - 1e-6) == pytest.approx(100e-9, rel=0.25)                                          # small-signal time constant beta * tf
    plain = pe.Circuit()
    plain.add(pe.VoltageSource("VC", "c", "0", 5.0), pe.CurrentSource("IB", "0", "b", Pulse(10e-6, 11e-6, 1e-6, 1e-9, 1e-9, 1.0, 2.0)))
    plain.add(dv.BJT("Q1", "c", "b", "0", "npn", is_=1e-14, bf=100))
    rp = plain.simulate(1e-9, 1e-6 + 100e-9)
    assert (-np.asarray(rp["I(VC)"]))[-1] > 1.05 * base                                                # without tf the collector current follows the step at once


def test_bjt_charge_parameters_from_a_model():
    nl = parse("* q\nVC c 0 5\nIB 0 b 10u AC 1\nQ1 c b 0 QM\n.model QM NPN(IS=1e-14 BF=100 TF=1n TR=10n CJE=2p VJE=0.75 MJE=0.33 CJC=1p VJC=0.7 MJC=0.4 FC=0.5)\n.op\n.end\n")
    q = nl.circuit.elements[-1]
    assert (q.tf, q.tr, q.cje, q.vje, q.mje, q.cjc, q.vjc, q.mjc, q.fc) == (1e-9, 1e-8, 2e-12, 0.75, 0.33, 1e-12, 0.7, 0.4, 0.5)


# ------------------------------------------------------------------------------------------ MOSFET weak inversion
def _id(vg, nsub=None, vd=2.0, lam=0.0):
    c = pe.Circuit()
    c.add(pe.VoltageSource("VD", "d", "0", vd), pe.VoltageSource("VG", "g", "0", vg))
    c.add(dv.MOSFET("M1", "d", "g", "0", "nmos", vto=1.0, kp=2e-4, w=100.0, nsub=nsub, lam=lam))      # wide device: the weak-inversion current stays above the GMIN floor
    return c.op()["I(M1)"]


def test_mosfet_subthreshold_slope_and_strong_inversion_match():
    assert _id(0.9) < 1e-11 and _id(0.9, 1.5) > 1e-7                                                    # level 1 cuts off sharply; the smooth model leaks
    slope = 1000 * 0.1 / math.log10(_id(0.8, 1.5) / _id(0.7, 1.5))
    assert slope == pytest.approx(1.5 * 59.5, rel=0.05)                                                  # n * 60 mV per decade
    assert 1000 * 0.1 / math.log10(_id(0.75, 1.0) / _id(0.65, 1.0)) == pytest.approx(59.5, rel=0.05)
    for vg in (2.0, 2.5, 3.0):                                                                           # well above threshold the square law is recovered
        assert _id(vg, 1.5) == pytest.approx(_id(vg), rel=0.03)
    assert _id(1.0, 1.5) < 5e-5 and _id(1.0, 1.5) > _id(0.9, 1.5)                                       # monotonic through threshold
    vals = [_id(v, 1.5) for v in np.linspace(0.4, 2.0, 30)]
    assert all(b > a for a, b in zip(vals, vals[1:]))
    assert _id(0.9, 1.5, vd=0.01) == pytest.approx(-math.expm1(-0.01 / (1.5 * 0.02585)) * _id(0.9, 1.5, vd=2.0), rel=0.1)       # small Vds: the current vanishes as 1 - exp(-Vds / n Vt)


def test_mosfet_smooth_model_derivatives_are_consistent():
    m = dv.MOSFET("M", "d", "g", "s", "nmos", vto=1.0, kp=2e-4, nsub=1.5, lam=0.05)
    h = 1e-7
    for vgs, vds in ((0.5, 1.0), (0.98, 0.05), (1.0, 0.3), (1.3, 0.2), (1.6, 2.0), (0.7, 0.01), (1.2, -0.4)):
        i, gm, gds, _ = m.model(vgs, vds)
        assert gm == pytest.approx((m.model(vgs + h, vds)[0] - m.model(vgs - h, vds)[0]) / (2 * h), rel=1e-3, abs=1e-12)
        assert gds == pytest.approx((m.model(vgs, vds + h)[0] - m.model(vgs, vds - h)[0]) / (2 * h), rel=1e-3, abs=1e-12)


def test_mosfet_nsub_from_a_model_and_in_a_cmos_inverter():
    nl = parse("* m\nVDD d 0 2\nVG g 0 0.9\nM1 d g 0 NM\n.model NM NMOS(VTO=1 KP=2e-4 NSUB=1.4)\n.op\n.end\n")
    assert nl.circuit.elements[-1].nsub == 1.4 and nl.op()["I(M1)"] > 1e-9
    inv = pe.Circuit()
    inv.add(pe.VoltageSource("VDD", "vdd", "0", 1.8), pe.VoltageSource("VIN", "in", "0", 0.0))
    inv.add(dv.MOSFET("MN", "out", "in", "0", "nmos", vto=0.5, kp=4e-4, nsub=1.3), dv.MOSFET("MP", "out", "in", "vdd", "pmos", vto=-0.5, kp=2e-4, nsub=1.3))
    lo = inv.op()["V(out)"]
    assert lo == pytest.approx(1.8, abs=1e-3)                                                              # input low: the PMOS pulls the output to the supply
    leak = abs(inv.op()["I(VDD)"])
    assert 0 < leak < 1e-6                                                                                 # static leakage current of the off NMOS


# ------------------------------------------------------------------------------------------ transmission line
def _line(rl, td=20e-9, z0=50.0, t_end=200e-9, dt=0.5e-9):
    c = pe.Circuit()
    c.add(pe.VoltageSource("VS", "s", "0", __import__("openpe.core.waveforms", fromlist=["Pulse"]).Pulse(0, 2, 10e-9, 1e-9, 1e-9, 1, 2)), pe.Resistor("RS", "s", "a", 50.0),
          dv.TransmissionLine("T1", "a", "b", z0, td), pe.Resistor("RL", "b", "0", rl))
    return c.simulate(dt, t_end)


def test_transmission_line_delay_and_reflections():
    r = _line(50.0)                                                                           # matched: the 1 V wave arrives after td and nothing comes back
    at = lambda res, name, t: float(np.interp(t, res.t, res[name]))
    assert at(r, "V(b)", 25e-9) < 0.05 and at(r, "V(b)", 40e-9) == pytest.approx(1.0, abs=1e-3)
    assert at(r, "V(b)", 190e-9) == pytest.approx(1.0, abs=1e-3) and at(r, "V(a)", 190e-9) == pytest.approx(1.0, abs=1e-3)
    assert r.t[np.argmax(r["V(b)"] > 0.5)] == pytest.approx(10.5e-9 + 20e-9, abs=1.5e-9)       # rising edge midpoint plus the delay
    o = _line(1e9)                                                                            # open end: total reflection doubles the voltage there, returns after 2 td
    assert at(o, "V(b)", 40e-9) == pytest.approx(2.0, abs=2e-3) and at(o, "V(a)", 45e-9) == pytest.approx(1.0, abs=1e-3) and at(o, "V(a)", 70e-9) == pytest.approx(2.0, abs=2e-3)
    s = _line(1e-3)                                                                           # shorted end: the reflected wave cancels it and the source current doubles
    assert at(s, "V(b)", 40e-9) == pytest.approx(0.0, abs=2e-3) and at(s, "V(a)", 70e-9) == pytest.approx(0.0, abs=2e-3)
    m = _line(150.0)                                                                          # mismatched load: reflection coefficient (RL - Z0) / (RL + Z0) = 0.5
    assert at(m, "V(b)", 40e-9) == pytest.approx(1.0 * (1 + 0.5), abs=2e-3) and at(m, "V(a)", 70e-9) == pytest.approx(1.0 + 0.5, abs=2e-3)
    assert m["I1(T1)"][np.searchsorted(m.t, 30e-9)] == pytest.approx(1.0 / 50.0, rel=0.02)    # the launched current is V / Z0
    for k in ("I1(T1)", "I2(T1)"):
        assert k in m.names or k in m.data


def test_transmission_line_dc_ac_and_errors():
    c = pe.Circuit()
    c.add(pe.VoltageSource("V1", "a", "0", 3.0), dv.TransmissionLine("T1", "a", "b", 50.0, 5e-9), pe.Resistor("RL", "b", "0", 100.0))
    op = c.op()
    assert op["V(b)"] == pytest.approx(3.0, abs=1e-5)                                          # a straight connection at DC
    td = 5e-9                                                                                   # quarter-wave section: Zin = Z0^2 / ZL
    q = pe.Circuit()
    q.add(dv.TransmissionLine("T1", "a", "b", 50.0, td), pe.Resistor("RL", "b", "0", 100.0))
    f = 1 / (4 * td)
    z = q.zin("a", [f]).z[0]
    assert z.real == pytest.approx(50.0 ** 2 / 100.0, rel=1e-3) and abs(z.imag) < 0.05
    half = pe.Circuit()                                                                         # half-wave: the load shows through unchanged
    half.add(dv.TransmissionLine("T1", "a", "b", 50.0, td), pe.Resistor("RL", "b", "0", 100.0))
    assert half.zin("a", [1 / (2 * td)]).z[0].real == pytest.approx(100.0, rel=1e-3)
    short = pe.Circuit()
    short.add(dv.TransmissionLine("T1", "a", "b", 50.0, td), pe.Resistor("RL", "b", "0", 1e-6))
    zs = short.zin("a", [f / 2]).z[0]                                                           # shorted stub: Z = j Z0 tan(theta)
    assert zs.real == pytest.approx(0.0, abs=0.01) and zs.imag == pytest.approx(50.0 * math.tan(math.pi / 4), rel=1e-3)
    with pytest.raises(ValueError):
        dv.TransmissionLine("T", "a", "b", z0=-1.0, td=1e-9)
    bad = pe.Circuit()
    bad.add(pe.VoltageSource("V1", "a", "0", 1.0), dv.TransmissionLine("T1", "a", "b", 50.0, 1e-9), pe.Resistor("RL", "b", "0", 50.0))
    with pytest.raises(ValueError):
        bad.simulate(2e-9, 20e-9)                                                               # delay shorter than the step
    nl = parse("* t\nV1 a 0 1\nTL1 a b z0=75 td=2n\nRL b 0 75\n.tran 0.5n 20n\n.end\n")
    assert nl.circuit.elements[1].z0 == 75.0 and nl.run()["V(b)"][-1] == pytest.approx(1.0, abs=1e-3)


def test_poles_and_zeros_reject_a_transmission_line():
    c = pe.Circuit()
    c.add(pe.VoltageSource("V1", "a", "0", 1.0), pe.Resistor("RS", "a", "b", 50.0), dv.TransmissionLine("T1", "b", "c", 50.0, 5e-9), pe.Resistor("RL", "c", "0", 50.0))
    with pytest.raises(ValueError, match="not rational"):
        c.pz("c", "V1")
    assert abs(c.op()["V(c)"] - 0.5) < 1e-3                              # the operating point and the transient are unaffected


# ------------------------------------------------------------------------------------------ netlist diagnostics
def test_check_names_the_cause_of_a_singular_matrix():
    cases = {
        "V1 a 0 5\nV2 a 0 3\nR1 a 0 1k\n": ("vloop", {"V1", "V2"}),
        "V1 a b 1\nV2 b c 1\nV3 c a 1\nR1 a 0 1\n": ("vloop", {"V1", "V2", "V3"}),
        "V1 a 0 1\nL1 a b 1m\nL2 b 0 1m\n": ("vloop", {"L1", "L2", "V1"}),
        "V1 a 0 1\nC1 a b 1u\nC2 b 0 1u\n": ("floating", {"b"}),
        "I1 0 a 1m\nC1 a 0 1u\n": ("isource-cut", {"a"}),
    }
    for body, (kind, items) in cases.items():
        issues = parse("* x\n" + body + ".end\n").circuit.check()
        assert [i.kind for i in issues] == [kind] and items <= set(issues[0].items) | set(issues[0].message.replace(",", " ").split())
    good = parse("* g\nV1 a 0 1\nE1 o 0 a 0 10\nRL o 0 1k\nQ1 c b 0 NPN\nRC c a 1k\nRB a b 100k\n.end\n")
    assert good.circuit.check() == []
    with pytest.raises(RuntimeError, match=r"Found: \[vloop\] loop of voltage-defined branches: V1 , V2"):
        parse("* x\nV1 a 0 5\nV2 a 0 3\nR1 a 0 1k\n.op\n.end\n").op()                              # the solver's own error now names the elements
    ng = pe.Circuit()
    ng.add(pe.Resistor("R1", "a", "b", 1.0))
    assert [i.kind for i in ng.check()] == ["no-ground"]
    sh = pe.Circuit()
    sh.add(pe.VoltageSource("V1", "a", "a", 1.0), pe.Resistor("R", "a", "0", 1.0))
    assert "short-circuited" in sh.check()[0].message


def test_bundled_circuits_have_no_false_alarms_and_check_cli(tmp_path, capsys):
    import glob
    import os

    from openpe.cli import main
    from openpe.formats.netlist import load
    root = os.path.join(os.path.dirname(__file__), "..", "circuits")
    nets = sorted(glob.glob(os.path.join(root, "*.net")))
    assert len(nets) > 20
    assert [os.path.basename(n) for n in nets if load(n).circuit.check()] == []
    ok = tmp_path / "ok.net"
    ok.write_text("* ok\nV1 a 0 1\nR1 a 0 1k\n.tran 1u 10u\n.measure max V(a)\n.end\n")
    assert main(["check", str(ok)]) == 0 and "no problems found" in capsys.readouterr().out
    bad = tmp_path / "bad.net"
    bad.write_text("* bad\nV1 a 0 1\nV2 a 0 2\nR1 a b 1k\nR2 b 0 1k\n.tran 1u 10u\n.measure max V(zz)\n.measure min I(RX)\n.stop V(out) > 3\n.end\n")
    assert main(["check", str(bad)]) == 1
    out = capsys.readouterr().out
    assert "[vloop]" in out and "[unknown-node] .measure refers to node 'zz'" in out and "[unknown-element] .measure refers to element 'RX'" in out
    assert "[unknown-node] .stop refers to node 'out'" in out and "4 problem(s)" in out
    assert main(["check", str(tmp_path / "missing.net")]) == 2


# ------------------------------------------------------------------------------------------ electro-thermal loop
def _et_circuit(rl=0.09, ron=10e-3):
    c = pe.Circuit()
    c.add(pe.Constant("g", 1.0))
    c.add(pe.VoltageSource("V1", "a", "0", 1.0), pe.Switch("S1", "a", "b", "g", ron=ron), pe.Resistor("RL", "b", "0", rl))
    return c


def test_electrothermal_loop_matches_the_fixed_point():
    pytest.importorskip("scipy")
    from scipy.optimize import brentq

    from openpe.analysis.electrothermal import electrothermal
    r = electrothermal(_et_circuit(), {"S1": {"rth": 20.0, "tc_ron": 0.006}}, 1e-6, 2e-4, window=1e-4, ta=25.0)
    ron = lambda t: 0.01 * (1 + 0.006 * (t - 25))
    exact = brentq(lambda t: 25 + 20 * ron(t) / (0.09 + ron(t)) ** 2 - t, 25, 200)
    assert r.converged and not r.runaway and r.iterations <= 8
    assert r.tj["S1"] == pytest.approx(exact, abs=0.6) and r.tj["S1"] > 25 + 20 * 0.99
    assert r.ron["S1"] == pytest.approx(ron(r.tj["S1"]), rel=1e-6) and r.loss["S1"] == pytest.approx((r.tj["S1"] - 25) / 20.0, rel=1e-6)
    assert len(r.history) == r.iterations and "converged" in r.to_text() and r.results is not None
    flat = electrothermal(_et_circuit(), {"S1": {"rth": 20.0}}, 1e-6, 2e-4, window=1e-4, ta=25.0)           # no temperature coefficient: one pass to the answer
    assert flat.converged and flat.iterations <= 3 and flat.tj["S1"] == pytest.approx(25 + 20 * 1.0, abs=0.6)
    hot = electrothermal(_et_circuit(), {"S1": {"rth": 20.0, "tc_ron": 0.006}}, 1e-6, 2e-4, window=1e-4, ta=80.0)
    assert hot.tj["S1"] > r.tj["S1"] + 50 and hot.loss["S1"] > r.loss["S1"]                          # a hotter ambient raises both the temperature and the loss
    foster = electrothermal(_et_circuit(), {"S1": {"stages": [(5.0, 0.01), (15.0, 1.0)], "tc_ron": 0.006}}, 1e-6, 2e-4, window=1e-4)
    assert foster.tj["S1"] == pytest.approx(r.tj["S1"], abs=0.2)                                      # stages add up in the steady state


def test_electrothermal_runaway_and_errors():
    from openpe.analysis.electrothermal import electrothermal
    run = electrothermal(_et_circuit(rl=0.0002, ron=0.1), {"S1": {"rth": 50.0, "tc_ron": 0.2}}, 1e-6, 2e-4, window=1e-4)     # constant voltage across a falling-resistance path: it runs away
    assert run.runaway and not run.converged
    with pytest.raises(ValueError):
        electrothermal(_et_circuit(), {"S1": {}}, 1e-6, 1e-4)
    with pytest.raises(ValueError):
        electrothermal(_et_circuit(), {"X9": {"rth": 1.0}}, 1e-6, 1e-4)
    with pytest.raises(ValueError):
        electrothermal(_et_circuit(), {"RL": {"rth": 1.0}}, 1e-6, 1e-4)


# ------------------------------------------------------------------------------------------ real inductor and capacitor
def test_real_inductor_self_resonance_and_losses():
    f = np.logspace(4, 9, 600)
    c = pe.Circuit()
    c.add(dv.RealInductor("L1", "a", "0", 10e-6, dcr=0.05, cp=5e-12, rp=20e3))
    z = c.zin("a", f)
    peak = [r for r in z.resonances() if r[2] == "parallel"]
    srf = 1 / (2 * math.pi * math.sqrt(10e-6 * 5e-12))
    assert len(peak) == 1 and peak[0][0] == pytest.approx(srf, rel=0.03) and peak[0][1] == pytest.approx(20e3, rel=0.15)        # the parallel loss resistance caps the peak
    assert z.mag[0] == pytest.approx(abs(complex(0.05, 2 * math.pi * f[0] * 10e-6)), rel=0.02)                                   # series DCR plus L at low frequency
    assert z.phase_deg[-1] < -60                                                                                                   # above the SRF the part is a capacitor
    dc = pe.Circuit()
    dc.add(pe.VoltageSource("V1", "in", "0", 1.0), pe.Resistor("R1", "in", "a", 0.95), dv.RealInductor("L1", "a", "0", 1e-3, dcr=0.05))
    assert dc.op()["V(a)"] == pytest.approx(0.05, rel=1e-6)                                                                        # a DC inductor is its winding resistance
    with pytest.raises(ValueError):
        dv.RealInductor("L1", "a", "0", -1.0)


def test_real_capacitor_esr_esl_and_leakage():
    f = np.logspace(4, 9, 600)
    c = pe.Circuit()
    c.add(dv.RealCapacitor("C1", "a", "0", 100e-6, esr=0.02, esl=10e-9, rleak=1e6))
    z = c.zin("a", f)
    series = [r for r in z.resonances() if r[2] == "series"]
    assert len(series) == 1 and series[0][0] == pytest.approx(1 / (2 * math.pi * math.sqrt(10e-9 * 100e-6)), rel=0.03) and series[0][1] == pytest.approx(0.02, rel=0.1)
    assert z.phase_deg[-1] > 60                                                                                                    # inductive above the resonance
    leak = pe.Circuit()
    leak.add(pe.VoltageSource("V1", "in", "0", 10.0), pe.Resistor("R1", "in", "a", 1e6), dv.RealCapacitor("C1", "a", "0", 1e-6, rleak=1e6))
    assert leak.op()["V(a)"] == pytest.approx(5.0, rel=1e-3)                                                                        # leakage forms a divider at DC
    ripple = pe.Circuit()                                                                                                           # a current step through an ESR makes an instant voltage step of I * ESR
    from openpe.core.waveforms import Pulse
    ripple.add(pe.CurrentSource("I1", "0", "a", Pulse(0.0, 2.0, 1e-6, 1e-9, 1e-9, 1.0, 2.0)), dv.RealCapacitor("C1", "a", "0", 1e-3, esr=0.05))
    r = ripple.simulate(10e-9, 2e-6)
    assert float(np.interp(1.02e-6, r.t, r["V(a)"])) == pytest.approx(2.0 * 0.05, rel=0.05)
    nl = parse("* p\nV1 in 0 1\nL1 in a 10u dcr=20m cp=5p rp=10k\nC1 a 0 100u esr=10m esl=5n rleak=1meg\n.op\n.end\n")
    li, ca = nl.circuit.elements[1], nl.circuit.elements[2]
    assert isinstance(li, dv.RealInductor) and (li.dcr, li.cp, li.rp) == (0.02, 5e-12, 1e4) and isinstance(ca, dv.RealCapacitor) and (ca.esr, ca.esl, ca.rleak) == (0.01, 5e-9, 1e6)
    assert nl.op()["V(a)"] == pytest.approx(1.0 * 1e6 / (1e6 + 0.02), rel=1e-3)
    plain = parse("* p\nV1 in 0 1\nL1 in a 10u\nC1 a 0 100u\n.end\n")
    assert type(plain.circuit.elements[1]).__name__ == "Inductor" and type(plain.circuit.elements[2]).__name__ == "Capacitor"


# ------------------------------------------------------------------------------------------ PWL from files and results
def test_pwl_from_csv_results_and_netlist(tmp_path):
    from openpe.core.waveforms import PWL
    f = tmp_path / "trace.csv"
    f.write_text("# measured\ntime_ms, volts\n0, 0\n1, 2\n2, 2\n3, 0\n")
    w = PWL.from_csv(str(f), tscale=1e-3)
    assert w(0.5e-3) == pytest.approx(1.0) and w(1.5e-3) == pytest.approx(2.0) and w(2.5e-3) == pytest.approx(1.0) and w(10e-3) == pytest.approx(0.0)
    rep = PWL.from_csv(str(f), tscale=1e-3, period=4e-3)
    assert rep(4.5e-3) == pytest.approx(1.0) and rep(9.5e-3) == pytest.approx(w(1.5e-3)) and rep(-1.0) == pytest.approx(0.0)
    sp = tmp_path / "space.txt"
    sp.write_text("0 1\n1 3\n")
    assert PWL.from_csv(str(sp))(0.5) == pytest.approx(2.0)
    (tmp_path / "bad.csv").write_text("a,b\nc,d\n")
    with pytest.raises(ValueError):
        PWL.from_csv(str(tmp_path / "bad.csv"))
    with pytest.raises(ValueError):
        PWL([(0, 0)], period=-1.0)
    with pytest.raises(ValueError):
        PWL([])
    stage1 = pe.Circuit()                                                                          # the output of one simulation drives the next
    stage1.add(pe.VoltageSource("V1", "in", "0", Pulse_for_replay()), pe.Resistor("R", "in", "out", 1e3), pe.Capacitor("C", "out", "0", 1e-6))
    r1 = stage1.simulate(10e-6, 5e-3)
    stage2 = pe.Circuit()
    stage2.add(pe.VoltageSource("V2", "x", "0", PWL.from_results(r1, "V(out)")), pe.Resistor("R2", "x", "0", 1e3))
    r2 = stage2.simulate(10e-6, 4e-3)
    assert np.allclose(r2["V(x)"], np.interp(r2.t, r1.t, r1["V(out)"]), atol=1e-6)
    nl = parse("* f\nV1 a 0 PWL(file=trace.csv tscale=1m)\nR1 a 0 1k\n.tran 10u 3m\n.end\n", base_dir=str(tmp_path))
    assert float(np.interp(1.5e-3, nl.run().t, nl.run()["V(a)"])) == pytest.approx(2.0, abs=1e-2)
    rn = parse(f"* f\nV1 a 0 PWL(file={f} tscale=1m repeat=4m vscale=2)\nR1 a 0 1k\n.tran 10u 6m\n.end\n").run()
    assert float(np.interp(5.5e-3, rn.t, rn["V(a)"])) == pytest.approx(4.0, abs=2e-2)


def Pulse_for_replay():
    from openpe.core.waveforms import Pulse
    return Pulse(0.0, 5.0, 0.5e-3, 1e-6, 1e-6, 2e-3, 10e-3)


# ------------------------------------------------------------------------------------------ named and derived measurements
_MEAS = ("* divider\nV1 in 0 10\nR1 in out 1k\nRL out 0 3k\nC1 out 0 1u\n.tran 10u 20m\n.window 5m\n"
         ".measure vout = mean V(out)\n.measure pout = power RL\n.measure pin = power V1\n.measure eff = pout / abs(pin)\n.measure ratio=vout/10\n"
         ".measure bad = pout / nothing\n.measure max V(out)\n.end\n")


def test_named_and_derived_measurements(capsys, tmp_path):
    from openpe.analysis.measures import NamedMeasure, eval_expression, evaluate, label
    from openpe.cli import main
    nl = parse(_MEAS)
    assert [label(m) for m in nl.measures] == ["vout", "pout", "pin", "eff", "ratio", "bad", "max V(out)"]
    assert isinstance(nl.measures[3], NamedMeasure) and nl.measures[3].is_expression and not nl.measures[0].is_expression
    errs = {}
    vals = evaluate(nl.run().last(nl.window), nl.measures, errs)
    assert vals["vout"] == pytest.approx(7.5, rel=1e-3) and vals["eff"] == pytest.approx(0.75, rel=2e-3)          # a 1 k / 3 k divider delivers 3/4 of its input power
    assert vals["ratio"] == pytest.approx(0.75, rel=1e-3) and vals["max V(out)"] == pytest.approx(7.5, rel=1e-3)
    assert math.isnan(vals["bad"]) and "unknown measurement 'nothing'" in errs["bad"]
    assert eval_expression("2 * (a + 3) ** 2 - sqrt(16) + max(a, 10) / abs(-5)", {"a": 1.0}) == pytest.approx(2 * 16 - 4 + 2)
    assert math.isnan(eval_expression("1 / a", {"a": 0.0}))
    for bad in ("__import__('os')", "a.real", "a +", "[1]"):
        with pytest.raises(ValueError):
            eval_expression(bad, {"a": 1.0})
    f = tmp_path / "m.net"
    f.write_text(_MEAS)
    assert main(["run", str(f)]) == 0
    out = capsys.readouterr()
    assert "eff" in out.out and "0.75" in out.out and "vout" in out.out and "max V(out)" in out.out
    assert "unknown measurement 'nothing'" in out.err
    step = ("* s\n.param RV=1k\nV1 in 0 10\nR1 in out {RV}\nRL out 0 3k\n.step param RV list 1k 3k\n.tran 10u 5m\n.measure vout = mean V(out)\n.measure drop = 10 - vout\n.end\n")
    header, rows, _ = parse(step).step_table()
    assert header == ["RV", "vout", "drop"] and rows[0][2] == pytest.approx(10 - rows[0][1]) and rows[1][1] == pytest.approx(5.0, rel=1e-3)
    assert parse("* q\nR1 a 0 1\n.measure x= 2\n.end\n").measures[0].name == "x"


def test_lossy_transmission_line():
    def run(r, rl=50.0):
        c = pe.Circuit()
        c.add(pe.VoltageSource("VS", "s", "0", __import__("openpe.core.waveforms", fromlist=["Pulse"]).Pulse(0, 2, 10e-9, 1e-9, 1e-9, 1, 2)), pe.Resistor("RS", "s", "a", 50.0),
              dv.TransmissionLine("T1", "a", "b", 50.0, 20e-9, r=r), pe.Resistor("RL", "b", "0", rl))
        return c.simulate(0.5e-9, 300e-9)
    lossless, lossy = run(0.0), run(5.0)
    assert lossy["V(b)"][-1] == pytest.approx(2.0 * 50.0 / (50.0 + 5.0 + 50.0), rel=1e-3)                  # DC: the series resistance joins the divider
    assert lossless["V(b)"][-1] == pytest.approx(1.0, abs=1e-3)
    at = lambda res, t: float(np.interp(t, res.t, res["V(b)"]))
    wave = 2.0 * 50.0 / (50.0 + 50.0 + 2.5)                                                                  # launched into the core through the source resistance and r / 2
    gamma = 2.5 / (50.0 + 2.5 + 50.0)                                                                       # reflection at the far end of the core (load plus r / 2 against Z0)
    first = at(lossy, 40e-9)
    assert first == pytest.approx(wave * (1 + gamma) * 50.0 / 52.5, abs=2e-3)                                # the first arrival, read at the load terminal
    op = run(5.0, 1e9)                                                                                      # open end: the doubled voltage is slightly below 2 V and settles at the source value
    assert 1.85 < at(op, 40e-9) < 2.0 and op["V(b)"][-1] == pytest.approx(2.0, abs=2e-3)
    assert lossy["I1(T1)"][-1] == pytest.approx(lossy["I2(T1)"][-1] * -1.0, rel=1e-3)                        # terminal currents: in at one end, out at the other
    with pytest.raises(ValueError):
        dv.TransmissionLine("T", "a", "b", 50.0, 1e-9, r=-1.0)
    zin = pe.Circuit()
    zin.add(dv.TransmissionLine("T1", "a", "b", 50.0, 5e-9, r=2.0), pe.Resistor("RL", "b", "0", 50.0))
    assert zin.zin("a", [1e7]).z[0].real == pytest.approx(52.0, rel=0.02)                                    # matched load plus the series loss
    assert parse("* t\nV1 a 0 1\nTL1 a b z0=50 td=2n r=3\nRL b 0 50\n.tran 0.5n 30n\n.end\n").run()["V(b)"][-1] == pytest.approx(50.0 / 53.0, rel=1e-3)


# ------------------------------------------------------------------------------------------ varistor and thermistor
def test_varistor_clamps_and_matches_the_power_law():
    from scipy.optimize import brentq
    c = pe.Circuit()
    c.add(pe.VoltageSource("V1", "in", "0", 400.0), pe.Resistor("RS", "in", "a", 100.0), dv.Varistor("MOV1", "a", "0", vref=300.0, iref=1e-3, alpha=30.0))
    op = c.op()
    exact = brentq(lambda v: (400.0 - v) / 100.0 - 1e-3 * (v / 300.0) ** 30.0, 1.0, 400.0)
    assert op["V(a)"] == pytest.approx(exact, rel=1e-4) and op["I(MOV1)"] == pytest.approx((400.0 - exact) / 100.0, rel=1e-3)
    assert 300.0 < op["V(a)"] < 370.0                                                              # a 400 V source is held to 365 V at 0.35 A: 300 V (350)^(1/30)
    low = pe.Circuit()
    low.add(pe.VoltageSource("V1", "in", "0", 150.0), pe.Resistor("RS", "in", "a", 100.0), dv.Varistor("MOV1", "a", "0", vref=300.0))
    assert low.op()["V(a)"] == pytest.approx(150.0, rel=1e-4) and abs(low.op()["I(MOV1)"]) < 1e-9     # half the nameplate voltage: practically open
    neg = pe.Circuit()
    neg.add(pe.VoltageSource("V1", "in", "0", -400.0), pe.Resistor("RS", "in", "a", 100.0), dv.Varistor("MOV1", "a", "0", vref=300.0, iref=1e-3, alpha=30.0))
    assert neg.op()["V(a)"] == pytest.approx(-exact, rel=1e-4)                                      # symmetric
    from openpe.core.waveforms import Pulse
    surge = pe.Circuit()                                                                            # a 2 kV surge through 5 ohm: the clamp voltage follows (i / iref)^(1/alpha)
    surge.add(pe.VoltageSource("V1", "in", "0", Pulse(0.0, 2000.0, 10e-6, 1e-6, 20e-6, 5e-6, 1.0)), pe.Resistor("RS", "in", "a", 5.0),
              dv.Varistor("MOV1", "a", "0", vref=300.0, iref=1e-3, alpha=30.0))
    r = surge.simulate(0.2e-6, 60e-6)
    i_pk = float(r["I(MOV1)"].max())
    assert float(r["V(a)"].max()) == pytest.approx(300.0 * (i_pk / 1e-3) ** (1 / 30.0), rel=0.01) and float(r["V(a)"].max()) < 500.0 and i_pk > 250.0
    energy = float(np.trapezoid(r["P(MOV1)"], r.t) if hasattr(np, "trapezoid") else np.trapz(r["P(MOV1)"], r.t))
    assert energy > 0.5
    for bad in (dict(vref=-1.0), dict(vref=100.0, iref=0.0), dict(vref=100.0, alpha=0.5)):
        with pytest.raises(ValueError):
            dv.Varistor("M", "a", "0", **bad)
    nl = parse("* v\nV1 in 0 400\nR1 in a 100\nMOV1 a 0 vref=300 iref=1m alpha=30\n.op\n.end\n")
    assert nl.op()["V(a)"] == pytest.approx(exact, rel=1e-4)


def test_thermistor_follows_the_beta_law_with_temperature():
    def v_out(temp, elem="NTC1"):
        nl = parse(f"* t\nV1 in 0 5\nR1 in out 10k\n{elem} out 0 r25=10k b=3950\n.temp {temp}\n.op\n.end\n")
        return nl.op()["V(out)"]
    assert v_out(25.0) == pytest.approx(2.5, rel=1e-6)                                                # r25 at 25 C: an even divider
    r_100 = 10e3 * math.exp(3950 * (1 / 373.15 - 1 / 298.15))
    assert v_out(100.0) == pytest.approx(5.0 * r_100 / (10e3 + r_100), rel=1e-6) and v_out(100.0) < 0.5 and v_out(0.0) > 3.5      # NTC: hot lowers the resistance
    assert v_out(100.0, "PTC1") > 4.5                                                                  # PTC: hot raises it
    c = pe.Circuit()
    c.add(pe.VoltageSource("V1", "in", "0", 5.0), pe.Resistor("R1", "in", "out", 10e3), dv.Thermistor("TH", "out", "0", 10e3, b=3950.0, temp=0.0))
    c.set_temperature(100.0)                                                                           # a thermistor with its own temperature ignores the circuit temperature
    assert c.op()["V(out)"] == pytest.approx(5.0 * 10e3 * math.exp(3950 * (1 / 273.15 - 1 / 298.15)) / (10e3 + 10e3 * math.exp(3950 * (1 / 273.15 - 1 / 298.15))), rel=1e-6)
    with pytest.raises(ValueError):
        dv.Thermistor("T", "a", "0", 0.0)


# ------------------------------------------------------------------------------------------ op-amp noise
def test_opamp_voltage_noise_with_flicker_corner_and_bandwidth():
    def amp(**kw):
        c = pe.Circuit()
        c.add(pe.VoltageSource("VIN", "in", "0", 0.0, ac=1.0))
        c.opamp("U1", "in", "inn", "out", gain=1e6, **kw)
        c.add(pe.Resistor("RF", "out", "inn", 10.0), pe.Resistor("RG", "inn", "0", 1.0))
        return c
    n = amp(en=10e-9).noise("out", [100.0, 1e4], source="VIN")
    assert "U1.en" in n.contrib and n.contrib["U1.en"][0] == pytest.approx(11 * 10e-9, rel=1e-3)               # noise gain 1 + RF / RG = 11
    assert n.onoise[0] == pytest.approx(11 * 10e-9, rel=0.01)
    quiet = amp().noise("out", [100.0], source="VIN")
    assert "U1.en" not in quiet.contrib and quiet.onoise[0] < 0.05 * n.onoise[0]                                # only the tiny resistors without the amplifier's noise
    f = [10.0, 100.0, 1e3, 1e4]
    fl = amp(en=10e-9, fce=1e3).noise("out", f, source="VIN").contrib["U1.en"]
    assert np.allclose(fl / (11 * 10e-9), np.sqrt(1 + 1e3 / np.array(f)), rtol=1e-3)                            # en sqrt(1 + fce / f)
    bw = amp(en=10e-9, gbw=10e6).noise("out", [1e3, 1e6, 1e8], source="VIN").contrib["U1.en"]
    assert bw[0] == pytest.approx(11 * 10e-9, rel=0.01) and bw[1] < 0.8 * bw[0] and bw[2] < 0.05 * bw[0]       # the closed-loop bandwidth GBW / 11 shapes it
    assert n.inoise[0] == pytest.approx(n.onoise[0] / 11.0, rel=0.01)                                           # input-referred: divided by the gain


def test_opamp_current_noise_through_a_source_resistance():
    c = pe.Circuit()
    c.add(pe.VoltageSource("VIN", "in", "0", 0.0, ac=1.0), pe.Resistor("RS", "in", "p", 1e6))
    c.opamp("U1", "p", "out", "out", gain=1e6, i_n=1e-12, fci=100.0)                                          # unity-gain follower with a 1 Mohm source resistance
    n = c.noise("out", [10.0, 1e4], source="VIN")
    assert n.contrib["U1.in+"][1] == pytest.approx(1e-12 * 1e6, rel=0.02)                                        # i_n x R = 1 uV/rtHz
    assert n.contrib["U1.in+"][0] == pytest.approx(1e-12 * 1e6 * math.sqrt(1 + 100 / 10.0), rel=0.02)
    rs = n.contrib["RS"][1]
    assert rs == pytest.approx(math.sqrt(4 * 1.380649e-23 * 300.15 * 1e6), rel=0.02)                              # the resistor's thermal noise is there too (129 nV/rtHz)
    nl = parse("* n\nVIN in 0 DC 0 AC 1\nR1 in inn 1k\nR2 out inn 10k\nXU1 OPAMP 0 inn out gain=1e6 en=8n i_n=0.5p fce=200\n.noise V(out) dec 5 10 1meg source=VIN\n.end\n")
    r = nl.noise()
    assert "XU1.en" in r.contrib and "XU1.in-" in r.contrib


# ------------------------------------------------------------------------------------------ junction FET
def _jfet(vg, vd=10.0, polarity="njf", vto=-2.0, beta=1e-3, lam=0.0, rs_gate=None):
    c = pe.Circuit()
    c.add(pe.VoltageSource("VDD", "d", "0", vd if polarity == "njf" else -vd), pe.VoltageSource("VG", "gg", "0", vg))
    c.add(pe.Resistor("RG", "gg", "g", rs_gate or 1e-3))
    c.add(dv.JFET("J1", "d", "g", "0", polarity, vto=vto, beta=beta, lam=lam))
    return c


def test_jfet_square_law_pinch_off_and_gate_junction():
    op = _jfet(0.0).op()
    assert op["I(J1)"] == pytest.approx(1e-3 * 4.0, rel=1e-6)                                      # Idss = beta Vto^2
    assert _jfet(-1.0).op()["I(J1)"] == pytest.approx(1e-3 * 1.0, rel=1e-6)                          # beta (Vgs - Vto)^2
    assert abs(_jfet(-2.0).op()["I(J1)"]) < 1e-9 and abs(_jfet(-3.0).op()["I(J1)"]) < 1e-9          # pinched off
    lam = _jfet(0.0, lam=0.05)
    assert lam.op()["I(J1)"] == pytest.approx(4e-3 * (1 + 0.05 * 10.0), rel=1e-6)
    tri = _jfet(0.0, vd=0.05).op()["I(J1)"]                                                         # triode: beta Vds (2 (Vgs - Vto) - Vds)
    assert tri == pytest.approx(1e-3 * 0.05 * (4.0 - 0.05), rel=1e-6)
    pj = _jfet(0.0, polarity="pjf", vto=2.0).op()["I(J1)"]
    assert pj == pytest.approx(-4e-3, rel=1e-6)                                                       # the p-channel mirror carries current the other way
    fwd = _jfet(0.9, rs_gate=1e3).op()                                                                # forward-biased gate: it clamps near a diode drop and steals current
    assert 0.5 < fwd["V(g)"] < 0.8 and fwd["I(RG)"] > 1e-5
    rev = _jfet(-1.0).op()
    assert abs(rev["I(RG)"]) < 1e-9                                                                   # reverse gate leakage is negligible
    with pytest.raises(ValueError):
        dv.JFET("J", "d", "g", "s", "njf", vto=1.0)
    with pytest.raises(ValueError):
        dv.JFET("J", "d", "g", "s", "xyz")
    with pytest.raises(ValueError):
        dv.JFET("J", "d", "g", "s", "njf", beta=0.0)


def test_jfet_small_signal_gain_and_netlist():
    c = pe.Circuit()
    c.add(pe.VoltageSource("VDD", "vdd", "0", 15.0), pe.VoltageSource("VG", "g", "0", -1.0, ac=1.0), pe.Resistor("RD", "vdd", "d", 2e3))
    c.add(dv.JFET("J1", "d", "g", "0", "njf", vto=-2.0, beta=1e-3))
    gm = 2 * 1e-3 * (-1.0 + 2.0)                                                                      # 2 beta (Vgs - Vto)
    a = c.ac([1e3], source="VG")
    assert abs(a["V(d)"][0]) == pytest.approx(gm * 2e3, rel=0.01) and (a["V(d)"][0].real < 0)         # inverting common-source gain gm RD
    n2 = parse("* j\nVDD d 0 10\nVG g 0 -1\nJ1 d g 0 JM\n.model JM NJF(VTO=-3 BETA=2m LAMBDA=0.02)\n.op\n.end\n")
    assert n2.op()["I(J1)"] == pytest.approx(2e-3 * 4.0 * (1 + 0.02 * 10), rel=1e-6)
    with pytest.raises(ValueError):
        parse("* j\nJ1 d g 0 NMOS\n.end\n")


def test_jfet_p_channel_from_a_model():
    nl = parse("* j\nVDD d 0 -10\nVG g 0 0\nJ1 d g 0 JM\n.model JM PJF(VTO=2 BETA=1m)\n.op\n.end\n")
    assert nl.op()["I(J1)"] == pytest.approx(-4e-3, rel=1e-6)


# ------------------------------------------------------------------------------------------ local-truncation-error step control
def _lte_rc(edge=3.3e-6):
    from openpe.core.waveforms import Pulse
    c = pe.Circuit()
    c.add(pe.VoltageSource("V1", "in", "0", Pulse(0, 5, edge, 1e-9, 1e-9, 1.0, 2.0)), pe.Resistor("R", "in", "out", 100.0), pe.Capacitor("C", "out", "0", 10e-9))
    return c


def test_lte_control_resolves_a_sharp_edge_within_a_coarse_output_step():
    c = _lte_rc()
    ref = c.simulate(1e-9, 10e-6)
    err = lambda r: float(np.abs(r["V(out)"] - np.interp(r.t, ref.t, ref["V(out)"])).max())
    fixed = c.simulate(0.5e-6, 10e-6)
    lte = c.simulate(0.5e-6, 10e-6, lte=True)
    tight = c.simulate(0.5e-6, 10e-6, lte=True, lte_rel=1e-5)
    assert len(lte.t) == len(fixed.t) == 21 and np.allclose(lte.t, fixed.t)                                    # same uniform output grid
    assert err(lte) < 0.05 * err(fixed) and err(tight) < 0.2 * err(lte)                                        # an order of magnitude better, and the tolerance controls it
    assert lte.meta["stats"]["lte_rejected"] > 0 and lte.meta["stats"]["steps"] > 20                          # it refined around the edge
    smooth = pe.Circuit()
    smooth.add(pe.VoltageSource("V1", "in", "0", 5.0), pe.Resistor("R", "in", "out", 1e3), pe.Capacitor("C", "out", "0", 1e-6))
    rs = smooth.simulate(0.2e-3, 10e-3, lte=True)
    assert float(np.abs(rs["V(out)"] - 5 * (1 - np.exp(-rs.t / 1e-3))).max()) < 5e-3                           # smooth waveform: a few steps are enough
    assert rs.meta["stats"]["steps"] < 90 and rs.meta["stats"]["lte_rejected"] <= 5


def test_lte_with_nonlinear_devices_events_stops_and_errors():
    rect = pe.Circuit()
    from openpe.core.waveforms import Sine
    rect.add(pe.VoltageSource("V1", "in", "0", Sine(5.0, 1e3)), dv.PNDiode("D1", "in", "out", is_=1e-14), pe.Resistor("RL", "out", "0", 1e3), pe.Capacitor("C", "out", "0", 2e-6))
    fine = rect.simulate(1e-7, 4e-3)
    lte = rect.simulate(2e-5, 4e-3, lte=True)
    ref = np.interp(lte.t, fine.t, fine["V(out)"])
    assert float(np.abs(lte["V(out)"] - ref).max()) < 0.05 and float(np.abs(rect.simulate(2e-5, 4e-3)["V(out)"] - ref).max()) > float(np.abs(lte["V(out)"] - ref).max())
    ch = pe.Circuit()
    ch.add(pe.VoltageSource("V1", "in", "0", 1.0), pe.Resistor("R", "in", "out", 1e3), pe.Capacitor("C", "out", "0", 1e-6))
    ch.at(2.5e-3, "V1", 3.0)                                                                                  # a scheduled value change falls between output times
    r = ch.simulate(1e-3, 6e-3, lte=True)
    v0 = 1 - math.exp(-2.5)
    assert r["V(out)"][2] == pytest.approx(1 - math.exp(-2.0), abs=3e-3)                                        # before the change
    assert r["V(out)"][-1] == pytest.approx(3.0 - (3.0 - v0) * math.exp(-3.5), abs=0.01)                          # and after it, with the new final value
    stop = _lte_rc().simulate(0.5e-6, 10e-6, lte=True, stop_when="V(out) > 2.5")
    assert stop.stopped["signal"] == "V(out)" and stop.t[-1] == pytest.approx(stop.stopped["time"]) and 3.3e-6 < stop.t[-1] < 4.5e-6
    blk = pe.Circuit()
    blk.add(pe.VoltageSource("V1", "in", "0", 1.0), pe.Resistor("R", "in", "0", 1.0), pe.Constant("k", 1.0))
    with pytest.raises(ValueError, match="control blocks"):
        blk.simulate(1e-6, 1e-5, lte=True)
    nl = parse("* l\nV1 in 0 PULSE(0 5 3.3u 1n 1n 1 2)\nR1 in out 100\nC1 out 0 10n\n.tran 0.5u 10u lte=1 lte_rel=1e-4\n.end\n")
    assert nl.tran["lte"] is True and nl.tran["lte_rel"] == 1e-4 and nl.run().meta["stats"]["steps"] > 20


# ------------------------------------------------------------------------------------------ saturable transformer and core loss
def _xfmr(**kw):
    from openpe.core.waveforms import Sine
    c = pe.Circuit()
    c.add(pe.VoltageSource("V1", "s", "0", Sine(325.0, 50.0, 0.0)), pe.Resistor("RS", "s", "p", 0.5))
    c.add(pe.Transformer("T1", "p", "0", "sec", "0", 1.0, lm=1.0, llk=5e-3, rp=0.1, **kw), pe.Resistor("RL", "sec", "0", 1e6))
    return c


def test_transformer_saturation_gives_inrush_and_core_loss_heats():
    lin = _xfmr().simulate(20e-6, 0.2)
    sat = _xfmr(isat=1.0).simulate(20e-6, 0.2)
    i_lin, i_sat = np.abs(lin["I(RS)"]), np.abs(sat["I(RS)"])
    assert i_lin.max() == pytest.approx(2 * 325.0 / (2 * math.pi * 50 * 1.0), rel=0.1)                           # linear core: the DC offset doubles the magnetising peak, nothing more
    assert i_sat.max() > 4.0 * i_lin.max()                                                                        # the same switch-on into a saturating core: inrush
    assert i_sat.max() > 5 * 1.0                                                                                 # many times the knee current
    assert "T1_Lm" in sat.meta["element_types"] and sat.meta["element_types"]["T1_Lm"] == "SaturableInductor"
    deep = _xfmr(isat=1.0, lsat=0.05).simulate(20e-6, 0.2)
    assert np.abs(deep["I(RS)"]).max() > i_sat.max()                                                              # a lower saturated inductance draws more current
    loss = _xfmr(rc=1e3).simulate(20e-6, 0.2)
    p_core = loss.last(0.1).power("T1_Rc")
    assert p_core == pytest.approx((325.0 / math.sqrt(2)) ** 2 / 1e3, rel=0.03)                                    # V_rms^2 / Rc
    assert loss.last(0.1).power("T1_Rc") > 20 * _xfmr(rc=1e6).simulate(20e-6, 0.2).last(0.1).power("T1_Rc")
    with pytest.raises(ValueError):
        pe.Transformer("T", "a", "0", "b", "0", 1.0, isat=1.0)
    nl = parse("* t\nV1 p 0 SIN(0 325 50)\nT1 p 0 s 0 1 lm=1 llk=5m isat=1 lsat=0.2 rc=10k\nRL s 0 1meg\n.tran 100u 20m\n.end\n")
    assert nl.circuit.elements[1].isat == 1.0 and nl.circuit.elements[1].rc == 1e4 and nl.run()["I(V1)"] is not None


# ------------------------------------------------------------------------------------------ multi-winding transformer
def test_multi_winding_transformer_ratios_balance_and_centre_tap():
    from openpe.core.waveforms import Sine
    c = pe.Circuit()
    c.add(pe.VoltageSource("V1", "p", "0", Sine(100.0, 1000.0)))
    c.add(pe.MultiWindingTransformer("TM1", "p", "0", [("a", "0", 5.0), ("b", "0", 2.0), ("c", "0", 1.0)], lm=1.0))
    c.add(pe.Resistor("RA", "a", "0", 10.0), pe.Resistor("RB", "b", "0", 25.0), pe.Resistor("RC", "c", "0", 50.0))
    r = c.simulate(5e-6, 4e-3)
    w = r.last(2e-3)
    assert w["V(a)"].max() == pytest.approx(20.0, rel=1e-3) and w["V(b)"].max() == pytest.approx(50.0, rel=1e-3) and w["V(c)"].max() == pytest.approx(100.0, rel=1e-3)
    ip = w["I(V1)"]
    expect = (w["V(a)"] / 10.0) / 5.0 + (w["V(b)"] / 25.0) / 2.0 + (w["V(c)"] / 50.0) / 1.0                    # ampere-turns: the primary carries the sum of the reflected secondary currents
    assert np.abs(np.abs(ip) - np.abs(expect)).max() < 0.02 * np.abs(expect).max() + 0.01
    assert w.power("V1") == pytest.approx(-sum(w.power(n) for n in ("RA", "RB", "RC")), rel=0.02)
    ct = pe.Circuit()                                                                                          # centre-tapped full-wave rectifier: two diodes, one transformer
    ct.add(pe.VoltageSource("V1", "p", "0", Sine(170.0, 50.0)), pe.MultiWindingTransformer("TM1", "p", "0", [("a", "ct", 5.0), ("ct", "b", 5.0)], lm=5.0))
    ct.add(pe.Resistor("RG", "ct", "0", 1e-3), pe.PNDiode("D1", "a", "out"), pe.PNDiode("D2", "b", "out"), pe.Resistor("RL", "out", "0", 20.0), pe.Capacitor("C1", "out", "0", 2e-3))
    rr = ct.simulate(20e-6, 0.2).last(0.1)
    assert 28.0 < rr["V(out)"].mean() < 33.3 and rr["V(out)"].max() < 34.0 and rr["V(out)"].max() - rr["V(out)"].min() < 6.0     # 34 V peak per half less the diode drop; both half cycles charge the capacitor (100 Hz ripple)
    rs = pe.Circuit()
    rs.add(pe.VoltageSource("V1", "p", "0", Sine(100.0, 1000.0)), pe.MultiWindingTransformer("TM1", "p", "0", [("a", "0", 2.0, 0.5, 1e-4)], lm=1.0, rp=0.1), pe.Resistor("RA", "a", "0", 10.0))
    assert rs.simulate(5e-6, 4e-3).last(2e-3)["V(a)"].max() < 50.0 * 0.99                                      # winding resistance and leakage drop some voltage under load
    assert pe.MultiWindingTransformer("X", "p", "0", [("a", "0", 2.0)], lm=1.0, isat=1.0).isat == 1.0
    for bad in (dict(windings=[]), dict(windings=[("a", "0")]), dict(windings=[("a", "0", -1.0)]), dict(windings=[("a", "0", 1.0)], isat=1.0)):
        with pytest.raises(ValueError):
            pe.MultiWindingTransformer("X", "p", "0", **bad)
    nl = parse("* m\nV1 p 0 SIN(0 100 1k)\nTM1 p 0 w1=a,0,5 w2=b,0,2,0.1,10u lm=1 isat=2\nRA a 0 10\nRB b 0 10\n.tran 5u 2m\n.end\n")
    assert len(nl.circuit.elements[1].windings) == 2 and nl.circuit.check() == [] and nl.run()["V(a)"].max() > 15.0


# ------------------------------------------------------------------------------------------ result export / import and harmonic measures
def test_results_export_import_round_trips_and_feeds_pwl(tmp_path):
    from openpe.core.results import Results
    from openpe.core.waveforms import PWL, Sine
    c = pe.Circuit()
    c.add(pe.VoltageSource("V1", "a", "0", Sine(2.0, 1e3)), pe.Resistor("R", "a", "b", 1e3), pe.Capacitor("C", "b", "0", 1e-7))
    r = c.simulate(2e-6, 4e-3)
    r.to_csv(str(tmp_path / "r.csv"), ["V(a)", "V(b)"])
    back = Results.from_csv(str(tmp_path / "r.csv"))
    assert back.names == ["V(a)", "V(b)"] and np.allclose(back["V(b)"], r["V(b)"], rtol=1e-8, atol=1e-9) and np.allclose(back.t, r.t)
    r.to_npz(str(tmp_path / "r.npz"), ["V(a)", "V(b)"])
    z = Results.from_npz(str(tmp_path / "r.npz"))
    assert np.array_equal(z["V(a)"], r["V(a)"]) and z.names == ["V(a)", "V(b)"]
    r.to_pwl("V(b)", str(tmp_path / "vb.txt"), tscale=1e-3, t_start=1e-3)
    w = PWL.from_csv(str(tmp_path / "vb.txt"), tscale=1e-3)
    assert w(0.5e-3) == pytest.approx(float(np.interp(1.5e-3, r.t, r["V(b)"])), abs=1e-6)                        # shifted to start at zero
    r.to_pwl("V(b)", str(tmp_path / "thin.txt"), max_points=100)
    assert len([ln for ln in (tmp_path / "thin.txt").read_text().splitlines() if not ln.startswith("*")]) <= 100
    nl = parse(f"* replay\nV2 x 0 PWL(file={tmp_path / 'vb.txt'} tscale=1m)\nR2 x 0 1k\n.tran 2u 2m\n.end\n")
    assert np.allclose(nl.run()["V(x)"][100], float(np.interp(0.2e-3 + 1e-3, r.t, r["V(b)"])), atol=5e-3)
    (tmp_path / "bad.csv").write_text("a,b\n1,2\n")
    with pytest.raises(ValueError):
        Results.from_csv(str(tmp_path / "bad.csv"))


def test_harmonic_and_ripple_measures():
    from openpe.analysis.measures import measure
    from openpe.core.waveforms import Sine
    c = pe.Circuit()
    c.add(pe.VoltageSource("V1", "a", "0", Sine(1.0, 1e3)), pe.VoltageSource("V3", "b", "a", Sine(0.2, 3e3, 90.0)), pe.Resistor("R", "b", "0", 100.0))
    r = c.simulate(2e-6, 5e-3)
    assert measure(r, "harm V(b) 1k 1 2") == pytest.approx(1.0, abs=2e-3) and measure(r, "harm V(b) 1k 3 2") == pytest.approx(0.2, abs=2e-3)
    assert measure(r, "harm V(b) 1k 2 2") < 2e-3 and abs(measure(r, "hphase V(b) 1k 1 2")) < 1.0 and measure(r, "ripple V(b)") == pytest.approx(measure(r, "pp V(b)"))
    with pytest.raises(ValueError):
        measure(r, "harm V(b)")
    nl = parse("* h\nV1 a 0 SIN(0 1 1k)\nR1 a 0 1k\n.tran 2u 3m\n.measure h1 = harm V(a) 1k 1 2\n.measure gain = h1 / 2\n.end\n")
    from openpe.analysis.measures import evaluate
    vals = evaluate(nl.run(), nl.measures)
    assert vals["h1"] == pytest.approx(1.0, abs=2e-3) and vals["gain"] == pytest.approx(0.5, abs=2e-3)


# ------------------------------------------------------------------------------------------ relay
def test_relay_operate_and_release_times_follow_the_coil():
    from openpe.core.waveforms import Pulse
    c = pe.Circuit()
    c.add(pe.VoltageSource("VC", "c", "0", Pulse(0, 12, 1e-3, 1e-6, 1e-6, 5e-3, 20e-3)), dv.Relay("RLY1", "c", "0", "a", "0", rcoil=120.0, lcoil=0.1, i_pull=50e-3, i_drop=20e-3))
    c.add(pe.VoltageSource("VL", "vl", "0", 24.0), pe.Resistor("RL", "vl", "a", 100.0))
    r = c.simulate(5e-6, 15e-3)
    s, t = r["S(RLY1)"], r.t
    pull = t[np.argmax(s > 0.5)]
    closed = np.nonzero(s > 0.5)[0]
    release = t[closed[-1] + 1]
    tau = 0.1 / 120.0
    assert pull == pytest.approx(1e-3 - tau * math.log(1 - 0.05 * 120 / 12.0), abs=3e-5)                       # coil current rises to i_pull
    assert release == pytest.approx(6.002e-3 + tau * math.log(0.1 / 0.02), abs=5e-5)                           # and decays from the holding current to i_drop: it drops out later than it pulls in
    assert np.count_nonzero(np.diff(s) != 0) == 2                                                               # one closing, one opening
    assert r["V(a)"][np.searchsorted(t, 4e-3)] == pytest.approx(24.0 * 0.01 / (100.0 + 0.01), rel=1e-3)        # closed: the load sees the contact resistance only
    assert r["V(a)"][np.searchsorted(t, 0.5e-3)] == pytest.approx(24.0, rel=1e-3) and r["I(RLY1_coil)"].max() == pytest.approx(0.1, rel=0.02)
    assert abs(r["I(RLY1)"][np.searchsorted(t, 4e-3)]) == pytest.approx(0.24, rel=0.02)                          # 24 V across the 100 ohm load


def test_relay_hysteresis_prevents_chatter_and_ac_contacts():
    from openpe.core.waveforms import Sine
    c = pe.Circuit()                                                                                            # a slow noisy ramp around the pull-in current must close it once
    c.add(pe.VoltageSource("VC", "c", "0", Sine(0.5, 5e3, 0.0, 6.0)), dv.Relay("RLY1", "c", "0", "a", "0", rcoil=120.0, lcoil=1e-3, i_pull=50e-3, i_drop=30e-3))
    c.add(pe.VoltageSource("VL", "vl", "0", 5.0), pe.Resistor("RL", "vl", "a", 100.0))
    r = c.simulate(2e-6, 2e-3)                                                                                  # coil current swings about 45 mA, 0.5 V ripple = 4 mA: inside the hysteresis band
    assert np.count_nonzero(np.diff(r["S(RLY1)"]) != 0) <= 1
    ac = pe.Circuit()
    ac.add(pe.VoltageSource("VC", "c", "0", 12.0), dv.Relay("RLY1", "c", "0", "a", "b", rcoil=120.0, lcoil=0.05, i_pull=50e-3, i_drop=20e-3))
    ac.add(pe.VoltageSource("VL", "s", "0", Sine(100.0, 50.0)), pe.Resistor("R1", "s", "a", 10.0), pe.Resistor("RL", "b", "0", 90.0))
    w = ac.simulate(50e-6, 0.1).last(0.04)
    assert w["V(b)"].max() == pytest.approx(90.0, rel=0.01) and w["V(b)"].min() == pytest.approx(-90.0, rel=0.01)   # the contact conducts both half cycles
    assert dv.Relay("R", "c", "0", "a", "b").i_pull > dv.Relay("R", "c", "0", "a", "b").i_drop
    for bad in (dict(i_pull=10e-3, i_drop=20e-3), dict(rcoil=0.0), dict(i_drop=0.0)):
        with pytest.raises(ValueError):
            dv.Relay("R", "c", "0", "a", "b", **bad)
    nl = parse("* r\nVC c 0 12\nRLY1 c 0 a 0 rcoil=120 lcoil=50m ipull=50m idrop=20m\nVL vl 0 24\nRL vl a 100\n.tran 20u 5m\n.end\n")
    assert nl.circuit.check() == [] and nl.run()["S(RLY1)"][-1] == 1.0


# ------------------------------------------------------------------------------------------ PLL, min/max, latch, dead band blocks
def test_three_phase_pll_locks_to_angle_frequency_and_amplitude():
    def pll(freq=50.0, phase=30.0, f0=50.0, t_end=0.4):
        text = (f"* pll\nB1 SINE a amp=325 freq={freq} phase={phase}\nB2 SINE b amp=325 freq={freq} phase={phase - 120}\nB3 SINE c amp=325 freq={freq} phase={phase + 120}\n"
                f"B4 PLL3 th f vd a b c f0={f0} vn=325\nV1 x 0 1\nR1 x 0 1\n.tran 100u {t_end}\n.end\n")
        return parse(text).run()
    r = pll()
    assert r["f"][-1] == pytest.approx(50.0, abs=1e-3) and r["vd"][-1] == pytest.approx(325.0, rel=1e-4)
    th_s = (2 * math.pi * 50.0 * r.t[-1] + math.radians(30.0) - math.pi / 2) % (2 * math.pi)                # a = V sin(wt + 30 deg) = V cos(wt - 60 deg)
    assert abs((r["th"][-1] - th_s + math.pi) % (2 * math.pi) - math.pi) < 2 * math.pi * 50.0 * 1e-4 * 1.05               # the output angle is the phase angle of a, one sample (omega dt) late
    off = pll(freq=52.0)
    assert off["f"][-1] == pytest.approx(52.0, abs=5e-3) and abs(off["f"][100] - 50.0) < 6.0 and abs(off["f"][2000] - 52.0) < 0.05     # it pulls in from a 2 Hz offset (about 4 Hz overshoot, settled by 0.2 s)
    assert off["th"].min() >= 0.0 and off["th"].max() <= 2 * math.pi
    with pytest.raises(ValueError):
        parse("* p\nB1 CONST a value=1\nB2 CONST b value=1\nB3 CONST c value=1\nB4 PLL3 th f vd a b c f0=0\nV1 x 0 1\nR1 x 0 1\n.tran 1u 2u\n.end\n")
    single = parse("* p\nB1 SINE v amp=1 freq=50\nB2 PLL th f v f0=50\nV1 x 0 1\nR1 x 0 1\n.tran 100u 0.5\n.end\n").run()
    assert single["f"][-1] == pytest.approx(50.0, abs=0.05)                                                   # the single-phase PLL is now available from the netlist


def test_min_max_sr_latch_and_deadband_blocks():
    text = ("* b\nB1 SINE s amp=2 freq=100\nB2 CONST k value=0.5\nB3 MAX mx s k\nB4 MIN mn s k\nB5 DEADBAND db s width=0.5\n"
            "B6 CONST hi value=1.5\nB7 COMPARATOR setp s hi\nB8 COMPARATOR rstp k s\nB9 SR q setp rstp\nV1 x 0 1\nR1 x 0 1\n.tran 10u 20m\n.end\n")
    r = parse(text).run()
    s = r["s"]
    assert np.allclose(r["mx"], np.maximum(s, 0.5)) and np.allclose(r["mn"], np.minimum(s, 0.5))
    assert np.allclose(r["db"], np.where(np.abs(s) <= 0.5, 0.0, s - np.sign(s) * 0.5)) and r["db"].max() == pytest.approx(1.5, rel=1e-3)
    q = r["q"]
    assert set(np.unique(q)) == {0.0, 1.0} and np.count_nonzero(np.diff(q) > 0) == 2 and np.count_nonzero(np.diff(q) < 0) == 2          # set above 1.5, reset below 0.5, held in between
    on = s[q > 0.5]
    assert on.min() < 1.5 and on.min() >= -1e-9                                                                                       # it stays set while the signal falls from 1.5 to 0.5
    from openpe.controls import blocks as cb
    both = cb.SRLatch("q", "s", "r")
    both.init(type("C", (), {})())
    assert both.step([1.0, 1.0], None) == 0.0 and cb.SRLatch("q", "s", "r", set_dominant=True).step([1.0, 1.0], None) in (0.0, 1.0)
    with pytest.raises(ValueError):
        cb.MinMax("o", ["a"], op="avg")
    with pytest.raises(ValueError):
        cb.DeadBand("o", "a", width=-1.0)


# ------------------------------------------------------------------------------------------ timers, one-shot, counter, multiplexer, peak hold
def _blocks(body, t_end=5e-3, dt=5e-6):
    return parse(f"* b\n{body}\nV1 x 0 1\nR1 x 0 1\n.tran {dt} {t_end}\n.end\n").run()


def _edges(r, name, rising=True):
    d = np.diff(np.asarray(r[name]))
    return r.t[1:][d > 0.5] if rising else r.t[1:][d < -0.5]


def test_timer_blocks_on_delay_off_delay_and_one_shot():
    r = _blocks("B1 SQUARE clk freq=1k duty=0.5\nB2 ONDELAY od clk delay=200u\nB3 OFFDELAY fd clk delay=300u\nB4 ONESHOT os clk width=100u\nB5 ONESHOT long clk width=2m")
    up_clk, dn_clk = _edges(r, "clk"), _edges(r, "clk", False)
    up_od = _edges(r, "od")
    assert np.allclose(up_od[1:4], up_clk[0:3] + 200e-6, atol=1.5e-5) and abs(up_od[0] - 200e-6) < 1.5e-5              # on-delay: the output rises 200 us after each input rising edge (the first one after the initial high)
    assert np.allclose(_edges(r, "od", False)[:3], dn_clk[:3], atol=1.5e-5)                              # and falls with the input
    assert np.allclose(_edges(r, "fd")[0:3], up_clk[0:3], atol=1.5e-5)                                    # off-delay: rises with the input
    assert np.allclose(_edges(r, "fd", False)[:3], dn_clk[:3] + 300e-6, atol=1.5e-5)                      # and holds 300 us after it falls
    rise_os, fall_os = _edges(r, "os"), _edges(r, "os", False)
    assert abs(fall_os[0] - 100e-6) < 1.5e-5 and np.allclose(fall_os[1:len(rise_os) + 1] - rise_os[:len(fall_os) - 1], 100e-6, atol=1.5e-5)      # a fixed width regardless of the input width
    assert len(_edges(r, "long")) == 1 and np.count_nonzero(r["long"] > 0.5) * 5e-6 == pytest.approx(2 * 2e-3, rel=0.05)     # not retriggerable: two 2 ms pulses in 5 ms, the 1 kHz edges inside them are ignored
    short = _blocks("B1 SQUARE clk freq=1k duty=0.1\nB2 ONDELAY od clk delay=200u")
    assert short["od"].max() == 0.0                                                                      # a 100 us input never outlasts a 200 us delay: debounced
    with pytest.raises(ValueError):
        _blocks("B1 CONST a value=1\nB2 ONESHOT o a width=0")


def test_counter_mux_and_peak_hold_blocks():
    r = _blocks("B1 SQUARE clk freq=1k duty=0.5\nB2 COUNTER n clk\nB3 COUNTER m clk modulo=3\nB4 SQUARE rst freq=200 duty=0.01\nB5 COUNTER z clk rst")
    assert r["n"][-1] == 6.0 and set(np.unique(r["m"])) == {0.0, 1.0, 2.0} and np.all(np.diff(r["n"]) >= 0) and r["z"].max() < r["n"].max() + 1e-9
    assert r["z"][-1] <= 1.0                                                                             # a reset every 5 ms clears it
    mux = _blocks("B1 RAMP s slope=800\nB2 CONST a value=10\nB3 CONST b value=20\nB4 CONST c value=30\nB5 MUX y s a b c")
    assert mux["y"][0] == 10.0 and mux["y"][-1] == 30.0 and set(np.unique(mux["y"])) == {10.0, 20.0, 30.0}                       # the index rounds and clamps
    pk = _blocks("B1 SINE s amp=1 freq=100\nB2 PEAK hold s\nB3 PEAK dec s tau=5m", t_end=40e-3)
    assert pk["hold"][-1] == pytest.approx(1.0, abs=2e-3) and np.all(np.diff(pk["hold"]) >= -1e-12)                      # holds the maximum
    assert 0.15 < pk["dec"][-1] < 1.0 and 0.15 < pk["dec"][4000:].min() < 0.8                                                # the decaying detector droops between peaks and is recharged by each one
    with pytest.raises(ValueError):
        _blocks("B1 CONST a value=1\nB2 MUX y a a")
    with pytest.raises(ValueError):
        _blocks("B1 CONST a value=1\nB2 COUNTER n a modulo=0")


# ------------------------------------------------------------------------------------------ IGBT turn-off tail
def _chopper(tail, tau=1e-6, t_end=2.2e-5):
    c = pe.Circuit()
    c.add(pe.Constant("d", 0.5), pe.PWM("g", "d", freq=20e3))
    c.add(pe.VoltageSource("VD", "vd", "0", 100.0), pe.Switch("S1", "vd", "sw", "g", ron=10e-3, body_diode=True, tail=tail, tail_tau=tau), pe.Diode("D1", "0", "sw", ron=10e-3))
    c.add(pe.Inductor("L1", "sw", "o", 1e-3, ic=10.0), pe.Resistor("RL", "o", "0", 0.01), pe.Capacitor("C1", "o", "0", 1e-3))
    return c.simulate(20e-9, t_end)


def test_igbt_tail_current_decays_and_adds_turn_off_loss():
    plain, tailed = _chopper(0.0), _chopper(0.2)
    k = int(np.nonzero(np.diff((tailed["g"] > 0.5).astype(int)) < 0)[0][0])
    i_off = float(tailed["I(S1)"][k])
    assert float(plain["I(S1)"][k + 5]) < 1e-3 * i_off                                                        # an ideal switch stops at once
    t_after = tailed.t[k + 1:] - tailed.t[k + 1]
    tail = tailed["I(S1)"][k + 1:]
    for tt in (0.5e-6, 1e-6, 2e-6):
        j = int(np.searchsorted(t_after, tt))
        assert tail[j] == pytest.approx(0.2 * i_off * math.exp(-tt / 1e-6), rel=0.05)                        # tail x I_off x exp(-t / tau)
    e_tail = float(np.trapezoid(tailed.voltage_across("S1")[k + 1:] * tail, t_after) if hasattr(np, "trapezoid") else np.trapz(tailed.voltage_across("S1")[k + 1:] * tail, t_after))
    assert e_tail == pytest.approx(100.0 * 0.2 * i_off * 1e-6, rel=0.08)                                       # ~ Vdc x tail x I_off x tau of extra loss
    e_plain = float(np.trapezoid(plain.voltage_across("S1")[k + 1:] * plain["I(S1)"][k + 1:], plain.t[k + 1:] - plain.t[k + 1]) if hasattr(np, "trapezoid")
                    else np.trapz(plain.voltage_across("S1")[k + 1:] * plain["I(S1)"][k + 1:], plain.t[k + 1:] - plain.t[k + 1]))
    assert e_plain < 0.01 * e_tail
    long = _chopper(0.2, tau=3e-6)
    assert float(long["I(S1)"][k + 100]) > float(tailed["I(S1)"][k + 100])                                  # a longer tau decays slower
    for bad in (dict(tail=-0.1), dict(tail=0.1, tail_tau=0.0)):
        with pytest.raises(ValueError):
            pe.Switch("S", "a", "b", "g", **bad)
    nl = parse("* t\nV1 a 0 10\nB1 CONST g value=1\nS1 a b g ron=10m tail=0.1 tail_tau=2u\nR1 b 0 1\n.tran 1u 10u\n.end\n")
    sw = next(e for e in nl.circuit.elements if e.name == "S1")
    assert sw.tail == 0.1 and sw.tail_tau == 2e-6


# ------------------------------------------------------------------------------------------ voltage-dependent capacitor and MOSFET output capacitance
def test_varcap_charge_probes_and_ac():
    q_exact = lambda v: 1e-9 * 3.0 / 0.5 * ((1 + v / 3.0) ** 0.5 - 1)
    c = pe.Circuit()
    c.add(pe.CurrentSource("I1", "0", "a", 1e-3), dv.VarCap("CV1", "a", "0", 1e-9, vj=3.0, m=0.5), pe.Resistor("R", "a", "0", 1e9))
    r = c.simulate(1e-9, 2e-6)
    v = float(r["V(a)"][-1])
    assert q_exact(v) == pytest.approx(1e-3 * 2e-6, rel=2e-3) and float(r["Q(CV1)"][-1]) == pytest.approx(q_exact(v), rel=1e-6)            # the charge delivered is q(v)
    assert float(r["C(CV1)"][-1]) == pytest.approx(1e-9 / math.sqrt(1 + v / 3.0), rel=1e-6) and float(r["C(CV1)"][-1]) < 0.8e-9              # it falls as the voltage rises
    lin = pe.Circuit()
    lin.add(pe.CurrentSource("I1", "0", "a", 1e-3), pe.Capacitor("C1", "a", "0", 1e-9), pe.Resistor("R", "a", "0", 1e9))
    assert float(lin.simulate(1e-9, 2e-6)["V(a)"][-1]) == pytest.approx(2.0, rel=1e-3) and v > 2.2                                           # a fixed 1 nF reaches 2 V for the same charge; the falling capacitance gets 2.33 V
    ac = pe.Circuit()                                                                                            # RC low-pass with the capacitor biased at 2 V through the source resistor
    ac.add(pe.VoltageSource("VS", "s", "0", 2.0, ac=1.0), pe.Resistor("RS", "s", "a", 1e3), dv.VarCap("CV1", "a", "0", 1e-9, vj=3.0, m=0.5))
    f3 = ac.ac(np.logspace(4, 8, 200), source="VS").bandwidth("V(a)")
    assert f3 == pytest.approx(1 / (2 * math.pi * 1e3 * 1e-9 / math.sqrt(1 + 2.0 / 3.0)), rel=0.04)
    dc = pe.Circuit()
    dc.add(pe.VoltageSource("V1", "a", "0", 5.0), dv.VarCap("CV1", "a", "0", 1e-9), pe.Resistor("R", "a", "0", 1e3))
    assert dc.op()["V(a)"] == pytest.approx(5.0, rel=1e-9) and abs(dc.op()["I(CV1)"]) < 1e-12                       # open in DC
    for bad in (dict(c0=0.0), dict(c0=1e-9, vj=0.0), dict(c0=1e-9, m=1.5)):
        with pytest.raises(ValueError):
            dv.VarCap("X", "a", "0", **bad)
    nl = parse("* v\nI1 0 a 1m\nCV1 a 0 c0=1n vj=3 m=0.5\nR1 a 0 1meg\n.tran 2n 1u\n.end\n")
    assert float(nl.run()["V(a)"][-1]) < 3.0 and nl.circuit.check() == []


def test_switch_output_capacitance_slows_the_node_and_stores_energy():
    def node(coss):
        c = pe.Circuit()
        c.add(pe.Constant("g", 0.0), pe.CurrentSource("I1", "0", "sw", 1.0), pe.Switch("S1", "sw", "0", "g", ron=1e-3, coss=coss, coss_vj=3.0, coss_m=0.5))
        return c.simulate(0.2e-9, 100e-9)
    none, with_c = node(0.0), node(500e-12)
    assert float(none["V(sw)"][-1]) > 1e5                                                                        # no capacitance: 1 A into the off-state resistance only (1 Mohm)
    v_end = float(with_c["V(sw)"][-1])
    q_in = 1.0 * 100e-9
    assert 1e-9 * 0 + 500e-12 * 3.0 / 0.5 * ((1 + v_end / 3.0) ** 0.5 - 1) == pytest.approx(q_in, rel=0.02)     # the node voltage follows the nonlinear charge q(v) = I t
    assert 100.0 < v_end < 3.0 * (0.5 * q_in / (500e-12 * 3.0) + 1) ** 2 + 1                                       # more than the linear estimate: dv/dt rises as C falls
    assert "S1_coss" in with_c.meta["element_types"] and with_c.meta["element_types"]["S1_coss"] == "VarCap"
    assert parse("* s\nV1 a 0 10\nB1 CONST g value=0\nS1 a b g coss=200p coss_vj=4\nR1 b 0 1k\n.tran 1n 10n\n.end\n").run() is not None


# ------------------------------------------------------------------------------------------ Monte Carlo over any analysis
def test_monte_carlo_and_worst_case_over_operating_point_ac_and_loop_gain(capsys, tmp_path):
    from openpe.analysis import tolerance as tol
    from openpe.cli import main
    text = "* bias\nV1 in 0 10\nR1 in out 1k\nR2 out 0 3k\n.op\n.mc 100 V(out) R1=1% R2=1% seed=3 limits=7.4,7.6\n.worst V(out) R1=1% R2=1%\n.end\n"
    nl = parse(text)
    mc = nl.mc()
    assert len(mc.values) == 100 and mc.nominal == pytest.approx(7.5) and mc.yield_fraction == 1.0 and 0.005 < mc.values.std() < 0.02
    assert np.allclose(parse(text).mc().values, mc.values)
    wc = nl.worst()
    assert wc.low == pytest.approx(7.5 * (1 - 0.0053), abs=0.01) and wc.high == pytest.approx(7.5 * (1 + 0.0053), abs=0.01)
    f = tmp_path / "bias.net"
    f.write_text(text)
    assert main(["run", str(f)]) == 0
    out = capsys.readouterr().out
    assert "Monte Carlo, 100 runs" in out and "worst case" in out
    with pytest.raises(ValueError):
        parse("* b\nV1 a 0 1\nR1 a 0 1\n.op\n.mc 5 mean V(a) R1=1%\n.end\n").mc()                         # an operating point has no 'mean'
    with pytest.raises(ValueError):
        parse("* b\nV1 a 0 1\nR1 a 0 1\n.tran 1u 10u\n.mc 5 V(a) R1=1%\n.end\n").mc()                     # a transient needs a measurement kind
    rc = pe.Circuit()                                                                                           # an RC filter's corner frequency over its component tolerances
    rc.add(pe.VoltageSource("V1", "in", "0", 0.0, ac=1.0), pe.Resistor("R1", "in", "out", 1e3), pe.Capacitor("C1", "out", "0", 1e-7))
    freqs = np.logspace(2, 5, 200)
    corner = lambda a: a.bandwidth("V(out)")
    m = tol.monte_carlo(rc, {"R1": 0.01, "C1": 0.10}, corner, lambda c: c.ac(freqs, source="V1"), n=60, seed=1)
    nominal = 1 / (2 * math.pi * 1e3 * 1e-7)
    assert m.nominal == pytest.approx(nominal, rel=0.02) and m.values.std() / m.values.mean() == pytest.approx(0.10 / 3 * 1.0, rel=0.4)
    w = tol.worst_case(rc, {"R1": 0.01, "C1": 0.10}, corner, lambda c: c.ac(freqs, source="V1"))
    assert w.low < nominal < w.high and w.high / w.low == pytest.approx((1.10 * 1.01) / (0.90 * 0.99), rel=0.05)
    loop = pe.Circuit()
    loop.add(pe.VoltageSource("VIN", "in", "0", 0.0), pe.VCVS("E1", "e1", "0", "in", "fb", 1e4), pe.Resistor("R1", "e1", "a", 1e3), pe.Capacitor("C1", "a", "0", 1.59e-6),
             pe.VCVS("E2", "e2", "0", "a", "0", 1.0), pe.Resistor("R2", "e2", "b", 1e3), pe.Capacitor("C2", "b", "0", 1.59e-9), pe.VoltageSource("VZ", "fb", "b", 0.0))
    pm = tol.monte_carlo(loop, {"C2": 0.2}, lambda g: g.phase_margin(), lambda c: c.loop_gain("VZ", np.logspace(0, 7, 300)), n=25, seed=2)
    assert 10 < pm.values.min() and pm.values.max() < 30 and pm.values.std() > 0.1                               # the phase margin of the two-pole loop spreads with C2


# ------------------------------------------------------------------------------------------ .step over non-transient analyses
def test_step_sweeps_ac_noise_and_operating_point_analyses_from_the_cli(capsys, tmp_path):
    from openpe.cli import main
    f = tmp_path / "s.net"
    f.write_text("* rc\n.param RV=1k\nV1 in 0 DC 0 AC 1\nR1 in out {RV}\nC1 out 0 100n\n.step param RV list 1k 2k\n.ac dec 10 10 1meg\n.noise V(out) dec 5 10 1meg source=V1\n.tf V(out) V1\n.end\n")
    assert main(["run", str(f)]) == 0
    out = capsys.readouterr().out
    assert out.count("--- RV = ") == 2 and "--- RV = 1000 ---" in out and "--- RV = 2000 ---" in out
    blocks = out.split("--- RV = 2000 ---")
    assert "high 1591 Hz" in blocks[0] and "high 795.7 Hz" in blocks[1]                                             # 1 / (2 pi R C) for each value
    assert blocks[0].count("Noise at V(out)") == 1 and blocks[1].count("transfer function") == 1
    g = tmp_path / "plain.net"
    g.write_text("* rc\nV1 in 0 DC 0 AC 1\nR1 in out 1k\nC1 out 0 100n\n.ac dec 10 10 1meg\n.plot V(out)\n.end\n")
    assert main(["run", str(g), "--plot", str(tmp_path / "ac.png")]) == 0
    assert "---" not in capsys.readouterr().out and (tmp_path / "ac_ac.png").exists()                              # unchanged without .step
    assert main(["run", str(f), "--plot", str(tmp_path / "st.png")]) == 0
    assert (tmp_path / "st_step0_ac.png").exists() and (tmp_path / "st_step1_ac.png").exists()                         # one plot per step value


# ------------------------------------------------------------------------------------------ temperature sweeps
def test_temperature_steps_from_the_netlist(capsys, tmp_path):
    from openpe.cli import main
    base = "* d\nV1 in 0 5\nR1 in d 1k\nD1 d 0 DM\n.model DM D(IS=1e-14 N=1)\n{x}\n.tran 1u 10u\n.measure vd = mean V(d)\n.end\n"
    tables = [parse(base.format(x=x)).step_table() for x in (".temp -40 27 125", ".step temp list -40 27 125", ".step param temp list -40 27 125")]
    for header, rows, _ in tables:
        assert header == ["temp", "vd"] and [r[0] for r in rows] == [-40.0, 27.0, 125.0]
        vd = [r[1] for r in rows]
        assert vd[0] > vd[1] > vd[2] and (vd[0] - vd[2]) / 165.0 == pytest.approx(1.7e-3, rel=0.2)                        # about -1.7 mV/K for a diode at this current
    assert np.allclose([r[1] for r in tables[0][1]], [r[1] for r in tables[1][1]])
    rng = parse(base.format(x=".step temp -40 125 55")).step_table()
    assert [round(float(r[0]), 6) for r in rng[1]] == [-40.0, 15.0, 70.0, 125.0]
    both = parse(base.format(x=".param RV=1k\n.step param RV list 1k 2k\n.temp 27 85")).step_table()
    assert len(both[1]) == 4 and both[0][0].startswith("RV") and "temp" in both[0][0]
    f = tmp_path / "t.net"
    f.write_text("* d\nV1 in 0 5\nR1 in d 1k\nD1 d 0 DM\n.model DM D(IS=1e-14 N=1)\n.temp 0 100\n.op\n.end\n")
    assert main(["run", str(f)]) == 0
    out = capsys.readouterr().out
    assert "--- temp = 0 ---" in out and "--- temp = 100 ---" in out
    one = parse("* d\nV1 in 0 5\nR1 in d 1k\nD1 d 0 DM\n.model DM D(IS=1e-14 N=1)\n.temp 85\n.op\n.end\n")
    assert one.steps == [] and one.circuit.temp_c == 85.0                                                                   # a single value is still a plain temperature


# ------------------------------------------------------------------------------------------ .step over component values
def test_step_over_component_values_and_unknown_names(capsys, tmp_path):
    from openpe.cli import main
    text = ("* d\nV1 in 0 10\nR1 in out 1k\nR2 out 0 1k\nC1 out 0 1u\n.step R2 list 1k 3k\n.step V1 5 15 5\n.window 5m\n.tran 10u 20m\n"
            ".measure vout = mean V(out)\n.end\n")
    header, rows, _ = parse(text).step_table()
    assert header == ["R2 x V1", "vout"] and len(rows) == 6
    for (r2, v1), vout in ((r[0], r[1]) for r in rows):
        assert vout == pytest.approx(v1 * r2 / (1e3 + r2), rel=5e-3)                                                      # the divider for every combination
    assert parse("* d\nV1 in 0 10\nR1 in out 1k\nR2 out 0 1k\n.step R2 1k 3k 1k\n.tran 10u 1m\n.measure v = mean V(out)\n.end\n").step_table()[1][2][0] == pytest.approx(3000.0)
    with pytest.raises(ValueError, match="no .param and no component"):
        parse("* d\nV1 in 0 10\nR1 in out 1k\nR2 out 0 1k\n.step R9 list 1k 2k\n.tran 10u 1m\n.end\n").step_table()
    mixed = parse("* d\n.param RV=1k\nV1 in 0 10\nR1 in out {RV}\nR2 out 0 1k\n.step param RV list 1k 3k\n.step R2 list 1k 2k\n.tran 10u 5m\n.window 2m\n.measure v = mean V(out)\n.end\n").step_table()
    assert len(mixed[1]) == 4 and mixed[1][1][1] == pytest.approx(10 * 2e3 / 3e3, rel=5e-3)                                  # a .param step and a component step together
    f = tmp_path / "c.net"
    f.write_text("* rc\nV1 in 0 DC 0 AC 1\nR1 in out 1k\nC1 out 0 100n\n.step C1 list 100n 200n\n.ac dec 10 10 1meg\n.end\n")
    assert main(["run", str(f)]) == 0
    out = capsys.readouterr().out
    assert "--- C1 = 1e-07 ---" in out and "high 1591 Hz" in out and "high 795.7 Hz" in out


# ------------------------------------------------------------------------------------------ three-phase transformer vector groups
def _bank(group, rload=100.0, **kw):
    c = pe.Circuit()
    c.add(pe.ThreePhaseSource("G1", "a", "b", "c", "0", 400.0, 50.0))
    c.add(pe.ThreePhaseTransformer("T1", "a", "b", "c", "a2", "b2", "c2", group=group, lm=10.0, **kw))
    for p in ("a2", "b2", "c2"):
        c.add(pe.Resistor("R" + p, p, "0", rload))
    return c


def test_three_phase_transformer_vector_groups_phase_shift_and_ratio():
    expected = {"Yy0": (1.0, 0.0), "Dd0": (1.0, 0.0), "Yd1": (1 / math.sqrt(3), -30.0), "Yd11": (1 / math.sqrt(3), 30.0),
                "Dy1": (math.sqrt(3), -30.0), "Dy11": (math.sqrt(3), 30.0), "Yy6": (1.0, 180.0), "Dd6": (1.0, 180.0)}
    for group, (ratio, shift) in expected.items():
        r = _bank(group, n=1.0).simulate(20e-6, 0.16).last(0.08)
        a1, p1 = r.harmonic("V(a,b)", 50.0, 1, cycles=4)
        a2, p2 = r.harmonic("V(a2,b2)", 50.0, 1, cycles=4)
        d = (p2 - p1 + 180.0) % 360.0 - 180.0
        assert a2 / a1 == pytest.approx(ratio, rel=2e-3), group                                                    # line-voltage ratio for unit winding ratio
        assert abs(((d - shift) + 180.0) % 360.0 - 180.0) < 0.2, group                                           # the vector group's phase displacement
    rated = _bank("Dy11", vll1=11000.0, vll2=400.0)                                                               # a 11 kV / 400 V distribution transformer from the line voltages
    assert rated.elements[1].n == pytest.approx(11000.0 / (400.0 / math.sqrt(3)))
    assert _bank("Yd11", vll1=400.0, vll2=230.0).elements[1].n == pytest.approx((400.0 / math.sqrt(3)) / 230.0)
    loaded = _bank("Dy11", vll1=400.0, vll2=230.0, rp=0.01, rs=1e-5, llk=1e-3).simulate(50e-6, 0.16).last(0.08)
    assert loaded["V(a2)"].max() == pytest.approx(230.0 / math.sqrt(3) * math.sqrt(2), rel=0.03)                     # a 400 V / 230 V bank: 230 V line-to-line on the wye side, less the small winding drop
    for bad in (dict(group="Xy0", n=1.0), dict(group="Yy0"), dict(group="Yy0", n=-1.0)):
        with pytest.raises(ValueError):
            pe.ThreePhaseTransformer("T", "a", "b", "c", "a2", "b2", "c2", **bad)
    nl = parse("* t\nG1 a b c 0 400 50\nT31 a b c a2 b2 c2 group=Yd11 vll1=400 vll2=230 lm=10\nRa a2 0 100\nRb b2 0 100\nRc c2 0 100\n.tran 50u 0.08\n.end\n")
    assert nl.circuit.elements[1].group == "Yd11" and nl.run()["V(a2)"].max() > 100.0


# ------------------------------------------------------------------------------------------ .nodeset
_LATCH = ("* cmos latch\nVDD vdd 0 3\nMN1 q qb 0 NMOS vto=0.7 kp=2e-4\nMP1 q qb vdd PMOS vto=-0.7 kp=1e-4\nMN2 qb q 0 NMOS vto=0.7 kp=2e-4\nMP2 qb q vdd PMOS vto=-0.7 kp=1e-4\n"
          "{ns}\n.op\n.tran 10n 100n init=op\n.end\n")


def test_nodeset_selects_the_state_of_a_bistable_circuit():
    nl = parse(_LATCH.format(ns=".nodeset V(q)=3 V(qb)=0"))
    assert nl.sim_opts["nodeset"] == {"q": 3.0, "qb": 0.0}
    hi = nl.op()
    assert hi["V(q)"] == pytest.approx(3.0, abs=1e-3) and hi["V(qb)"] == pytest.approx(0.0, abs=1e-3)
    lo = parse(_LATCH.format(ns=".nodeset V(q)=0 V(qb)=3")).op()
    assert lo["V(q)"] == pytest.approx(0.0, abs=1e-3) and lo["V(qb)"] == pytest.approx(3.0, abs=1e-3)                          # the other stable state
    none = parse(_LATCH.format(ns="")).op()
    assert 0.5 < none["V(q)"] < 2.5 and none["V(q)"] == pytest.approx(none["V(qb)"], abs=1e-6)                                  # without it the symmetric (metastable) point is found
    run = parse(_LATCH.format(ns=".nodeset V(q)=3 V(qb)=0")).run()
    assert run["V(q)"][-1] == pytest.approx(3.0, abs=1e-3) and run["V(qb)"][-1] == pytest.approx(0.0, abs=1e-3)                  # a transient started from the operating point stays in the chosen state
    with pytest.raises(ValueError, match="unknown node"):
        parse(_LATCH.format(ns=".nodeset V(zz)=1")).op()
    lin = parse("* l\nV1 a 0 5\nR1 a b 1k\nR2 b 0 1k\n.nodeset V(b)=4\n.op\n.end\n").op()
    assert lin["V(b)"] == pytest.approx(2.5)                                                                                   # a linear circuit ignores it
    assert not any(".nodeset" in w for w in nl.warnings)


# ------------------------------------------------------------------------------------------ lines the schematic editor emits for its newer parts
def test_editor_part_netlist_lines_parse_and_simulate():
    lines = ("V1 a 0 DC 10 SIN(0 10 50 0)\nMOV1 a 0 vref=300 iref=1m alpha=30\nNTC1 a b r25=10k b=3950\nPTC2 b 0 r25=100 b=3000 temp=40\nCV1 b c c0=10p vj=0.7 m=0.5\n"
             "R9 c 0 1k\nJ1 d a 0 NJF vto=-2 beta=1m lam=0\nR8 e d 1k\nV2 e 0 5\nRLY1 a 0 x y rcoil=100 lcoil=50m ipull=40m idrop=20m ron=10m\nR7 x 0 1k\nTL1 a t z0=50 td=100u\nR6 t 0 50\n"
             "G1 p q r 0 400 50\nT31 p q r s1 s2 s3 group=Dy11 vll1=400 vll2=230 lm=10 llk=1m rs=10m n2=0\nRa s1 0 10\nRb s2 0 10\nRc s3 0 10\n")
    nl = parse("* editor parts\n" + lines + ".tran 20u 20m\n.end\n")
    res = nl.run()
    assert len(res.t) > 100
    types = {type(e).__name__ for e in nl.circuit.elements}
    assert {"Varistor", "Thermistor", "VarCap", "JFET", "Relay", "TransmissionLine"} <= types
