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
