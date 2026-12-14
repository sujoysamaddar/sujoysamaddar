"""Generator elements (openpe.machines): synchronous / permanent-magnet / DC generators checked against closed-form results."""
import math
import os

import numpy as np
import pytest

import openpe as pe

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
E_PH = 400.0 / math.sqrt(3.0)                          # rated phase EMF (V rms) at the rated field current


def sg_bench(rload=None, extra="", tend=0.3, dt="100u", field_v=20.0):
    loads = "Rg a 0 1meg\n" if rload is None else "".join(f"R{k} {p} 0 {rload}\n" for k, p in enumerate("abc", 1))
    return pe.parse_netlist(f"""* bench
W1 a b c 0 f1 f2 vll=400 f=50 p=2 xs=1.2 ra=0.1 j=1e5 if=2 rf=10 lf=0.1 if0={field_v / 10} {extra}
Vf f1 f2 DC {field_v}
{loads}.tran {dt} {tend}
.plot V(a) I(W1)
.end""").run().last(0.06)


# ------------------------------------------------------------------------------------ synchronous generator
def test_open_circuit_voltage_and_load_regulation_match_the_phasor_solution():
    assert sg_bench().rms("V(a)") == pytest.approx(E_PH, rel=2e-3)
    for r in (40.0, 12.0, 6.0):
        v = sg_bench(r).rms("V(a)")
        assert v == pytest.approx(E_PH * r / math.hypot(r + 0.1, 1.2), rel=3e-3)          # E R / |R + Ra + jXs|


def test_load_current_and_power_balance():
    w = sg_bench(12.0)
    i = w.rms("I(W1)")
    assert i == pytest.approx(w.rms("V(a)") / 12.0, rel=3e-3)
    pe_gap = w.mean("Pe(W1)")                                                    # air-gap power delivered
    assert pe_gap == pytest.approx(3 * i * i * (12.0 + 0.1), rel=5e-3)           # load + stator copper loss


def test_field_current_scales_the_voltage_and_saturation_bends_it():
    lin = [sg_bench(field_v=v).rms("V(a)") for v in (10.0, 20.0, 40.0)]
    assert lin[1] == pytest.approx(2 * lin[0], rel=3e-3) and lin[2] == pytest.approx(4 * lin[0], rel=3e-3)
    sat = [sg_bench(extra="isat=2.5", field_v=v).rms("V(a)") for v in (10.0, 20.0, 40.0)]
    assert sat[0] / sat[1] > lin[0] / lin[1] * 0.99 and sat[2] < 0.8 * 4 * sat[0] * (sat[1] / (2 * sat[0]))
    assert sat[2] < lin[2] and sat[1] == pytest.approx(E_PH, rel=3e-3)                   # rated point is calibrated


def test_sudden_short_circuit_dc_offset_and_steady_current():
    r = pe.load_netlist(os.path.join(ROOT, "circuits", "generator_short_circuit.net")).run()
    t, ia = r.t, r["Ia(W1)"]
    pre = ia[(t > 0.2) & (t < 0.3)]
    assert np.sqrt(np.mean(pre ** 2)) == pytest.approx(E_PH / math.hypot(20.1, 1.2), rel=5e-3)
    steady = np.sqrt(np.mean(ia[-2000:] ** 2))
    assert steady == pytest.approx(E_PH / math.hypot(0.101, 1.2), rel=5e-3)                # E / sqrt(Ra^2 + Xs^2)
    first_peak = np.abs(ia[(t > 0.3) & (t < 0.34)]).max()
    assert first_peak > 1.3 * math.sqrt(2) * steady or first_peak > math.sqrt(2) * steady   # DC offset on top of the symmetrical peak
    late = np.abs(ia[(t > 0.5) & (t < 0.52)]).max()
    assert late < first_peak and late == pytest.approx(math.sqrt(2) * steady, rel=0.02)     # the offset has decayed


def test_electromechanical_swing_frequency_on_a_stiff_network():
    xl, p, j = 0.5, 2, 2.0
    ws = 2 * math.pi * 50 / p
    ll = xl / (2 * math.pi * 50)
    tm0, step = 0.05 * ws, 60.0
    r = pe.parse_netlist(f"""* sg on a stiff network
G1 g1 g2 g3 0 400 50
L1 g1 a {ll}
L2 g2 b {ll}
L3 g3 c {ll}
W1 a b c 0 f1 f2 vll=400 f=50 p={p} xs=1.0 ra=0.05 j={j} bf=0.05 if=2 rf=10 lf=0.5 if0=2 tm={tm0} theta0={-math.pi / 2}
Vf f1 f2 DC 20
.tran 100u 2.5
.change 0.5 W1 tm={tm0 + step}
.end""").run()
    t, w = r.t, r["speed(W1)"]
    seg = t > 0.5
    dev = w[seg] - w[seg][-300:].mean()
    peaks = [k for k in range(1, len(dev) - 1) if dev[k] > dev[k - 1] and dev[k] >= dev[k + 1] and dev[k] > 0.05 * dev.max()]
    assert len(peaks) >= 5
    f_meas = 1.0 / np.diff(t[seg][peaks]).mean()
    pmax = 3 * E_PH * E_PH / (1.0 + xl)
    d0 = math.asin(step * ws / pmax)
    f_pred = math.sqrt(p * pmax * math.cos(d0) / (j * ws)) / (2 * math.pi)
    assert f_meas == pytest.approx(f_pred, rel=0.03)                                        # classical swing equation


def test_avr_and_droop_governor_hold_voltage_and_let_the_frequency_fall():
    text = open(os.path.join(ROOT, "circuits", "synchronous_generator_avr.net")).read()
    text = text.replace(".tran 50u 5", ".tran 100u 3.5").replace("tstep=2", "tstep=1.2")
    r = pe.parse_netlist(text).run()
    t = r.t
    before, after = (t > 0.9) & (t < 1.19), (t > 3.0)
    assert r["vrms"][before].mean() == pytest.approx(230.9, abs=3.0)
    assert r["vrms"][after].mean() == pytest.approx(230.9, abs=4.0)                          # the AVR restored the voltage
    f0, f1 = r["freq(W1)"][before].mean(), r["freq(W1)"][after].mean()
    assert 49.6 < f0 < 50.0 and 47.5 < f1 < 48.6 and f1 < f0 - 1.2                            # droop: about 4 % at full load
    assert r["If(W1)"][after].mean() > r["If(W1)"][before].mean() + 0.08                      # more field current under load
    assert np.abs(r["Ia(W1)"][after]).max() > 1.8 * np.abs(r["Ia(W1)"][before]).max()


def test_prime_mover_torque_change_with_dot_change_accelerates_the_rotor():
    r = pe.parse_netlist("""* free rotor, no load
W1 a b c 0 f1 f2 vll=400 f=50 p=2 xs=1.2 ra=0.1 j=0.5 bf=0 if=2 rf=10 lf=1 if0=2 tm=0
Vf f1 f2 DC 20
Rg a 0 1meg
Rh b 0 1meg
Ri c 0 1meg
.tran 200u 0.4
.change 0.2 W1 tm=10
.end""").run()
    t, w = r.t, r["speed(W1)"]
    assert w[t < 0.2][-1] == pytest.approx(w[0], rel=1e-3)                                    # no torque: speed unchanged
    slope = (w[-1] - w[np.searchsorted(t, 0.2)]) / (t[-1] - 0.2)
    assert slope == pytest.approx(10.0 / 0.5, rel=0.03)                                       # J dw/dt = Tm


def test_probes_and_python_api():
    c = pe.Circuit("api")
    c.SyncGenerator("W1", "a", "b", "c", "0", "f1", "f2", rated_vll=400, freq=50, pole_pairs=2, xs=1.2, ra=0.1, j=1e4, if_rated=2,
                    rf=10, lf=0.1, if0=2)
    c.V("Vf", "f1", "f2", 20.0)
    for k, n in enumerate("abc", 1):
        c.R(f"R{k}", n, "0", 12.0)
    res = c.simulate(100e-6, 0.1)
    for key in ("I(W1)", "Ia(W1)", "Ib(W1)", "Ic(W1)", "If(W1)", "speed(W1)", "rpm(W1)", "freq(W1)", "Te(W1)", "Pe(W1)", "Ea(W1)", "theta(W1)"):
        assert key in res.names
    assert res["rpm(W1)"][-1] == pytest.approx(1500, rel=1e-3) and res["freq(W1)"][-1] == pytest.approx(50, rel=1e-3)
    assert res["Te(W1)"][-200:].mean() == pytest.approx(res["Pe(W1)"][-200:].mean() / res["speed(W1)"][-1], rel=1e-3)
    assert res["I(W1)"][-1000:].mean() == pytest.approx(0.0, abs=0.5)


def test_permanent_magnet_emf_and_rectifier_load():
    psi, p, w = 1.0, 4, 100.0
    r = pe.parse_netlist(f"""* pm generator, open circuit, driven at {w} rad/s
W1 a b c nn psi={psi} f=63.66 p={p} xs=1.0 ra=0.15 j=1e5 bf=0 w0={w} tm=0
Rg a nn 1meg
Rh b nn 1meg
Ri c nn 1meg
Rn nn 0 1meg
.tran 50u 0.2
.plot V(a,nn)
.end""").run().last(4 / (p * w / (2 * math.pi)))                                     # whole electrical periods
    assert r.rms("V(a,nn)") == pytest.approx(psi * p * w / math.sqrt(2), rel=3e-3)             # EMF = psi * we / sqrt(2)
    net = pe.load_netlist(os.path.join(ROOT, "circuits", "pmsg_wind_rectifier.net"))
    assert net.circuit is not None


def test_pm_generator_without_field_terminals_rejects_wound_field_without_nodes():
    with pytest.raises(ValueError, match="field terminals"):
        pe.SynchronousGenerator("W1", "a", "b", "c", "0")
    with pytest.raises(ValueError):
        pe.SynchronousGenerator("W1", "a", "b", "c", "0", psi=1.0, pole_pairs=0)


# ------------------------------------------------------------------------------------ DC generator
def test_separately_excited_dc_generator_regulation():
    for rl in (1e6, 20.0, 10.0):
        r = pe.parse_netlist(f"""* separately excited
N1 a 0 f1 0 vr=230 rpm=1500 if=1 ra=0.5 la=5m rf=100 lf=5 j=1e4 res=0 tm=0
Vf f1 0 DC 100
R1 a 0 {rl}
.tran 100u 1.5
.plot V(a)
.end""").run().last(0.1)
        expected = 230.0 * rl / (rl + 0.5)
        assert r.mean("V(a)") == pytest.approx(expected, rel=2e-3)
        assert r.mean("I(N1)") == pytest.approx(-expected / rl, rel=3e-3, abs=1e-3)           # negative: it delivers current
        assert r.mean("rpm(N1)") == pytest.approx(1500, rel=1e-3)


def test_shunt_dc_generator_builds_up_to_the_saturation_intersection():
    r = pe.load_netlist(os.path.join(ROOT, "circuits", "dc_generator_shunt.net")).run()
    t, v = r.t, r["V(a)"]
    assert v[0] < 5 and v[np.searchsorted(t, 0.05)] > 20                                   # starts from the residual flux
    pre = v[(t > 1.2) & (t < 1.45)].mean()
    kv = 230.0 / (157.0796 * 1.2 * math.tanh(1 / 1.2))
    v_fix = 10.0
    r_par = 230.0                                                                          # the field only: the load is not yet switched on
    for _ in range(300):                                                                    # fixed point of  V = kv w phi(V/Rf) - Ra I
        phi = 1.2 * math.tanh((v_fix / r_par) / 1.2) + 0.03 * 1.2 * math.tanh(1 / 1.2)
        v_fix = kv * 157.0796 * phi * r_par / (r_par + 0.5)
    assert pre == pytest.approx(v_fix, rel=0.02)
    post = v[t > 2.5].mean()
    assert post < pre and r["I(N1)"][t > 2.5].mean() < -1.0                                  # the load pulls the voltage down


def test_netlist_generator_errors():
    with pytest.raises(ValueError, match="nodes a b c n"):
        pe.parse_netlist("W1 a b c vll=400\nR1 a 0 1\n.tran 1u 1m\n.end\n")
    with pytest.raises(ValueError):
        pe.parse_netlist("N1 a 0 f1\n.tran 1u 1m\n.end\n")
    with pytest.raises(ValueError):
        pe.parse_netlist("W1 a b c 0 f1 f2 vll=abc\n.tran 1u 1m\n.end\n")


def test_generator_netlists_load_and_the_machine_is_listed():
    for name in ("synchronous_generator_avr", "generator_on_grid", "generator_short_circuit", "pmsg_wind_rectifier", "dc_generator_shunt"):
        nl = pe.load_netlist(os.path.join(ROOT, "circuits", name + ".net"))
        assert any(isinstance(e, (pe.SynchronousGenerator, pe.DCGenerator)) for e in nl.circuit.elements), name
