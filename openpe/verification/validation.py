"""Self-validation against closed-form references.

    python -m openpe validate            # prints the table, exit status 1 if any case is out of tolerance
    from openpe import validation; rows = validation.run()

Every case simulates a small circuit and compares one number with an analytic or textbook result
(time constants, damping, rectifier averages, converter transfer ratios, filter corners, resonance,
transformer ratio, loss balance, thermal impedance, machine constants, load flow).  It checks the
solver against mathematics, not against another simulator: run the same circuits in LTspice or PLECS
if you need a cross-tool comparison.  Tolerances are stated per case.
"""
import math
from dataclasses import dataclass

import numpy as np

import openpe as pe
from openpe.core.waveforms import Sine


@dataclass
class Case:
    name: str
    reference: float
    value: float
    tol: float                    # relative tolerance
    unit: str = ""
    note: str = ""

    @property
    def error(self):
        return abs(self.value - self.reference) / max(abs(self.reference), 1e-30)

    @property
    def passed(self):
        return self.error <= self.tol


def _rc_step():
    c = pe.Circuit("rc")
    c.V("V1", "in", "0", 5.0)
    c.R("R1", "in", "out", 1e3)
    c.C("C1", "out", "0", 1e-6)
    r = c.simulate(1e-6, 3e-3)
    v = float(np.interp(1e-3, r.t, r["V(out)"]))
    return Case("RC step at t = tau", 5 * (1 - math.e ** -1), v, 2e-3, "V", "v(tau) = Vs (1 - 1/e)")


def _rlc_overshoot():
    R, L, C = 20.0, 1e-3, 1e-6
    zeta = R / 2 * math.sqrt(C / L)
    c = pe.Circuit("rlc")
    c.V("V1", "in", "0", 1.0)
    c.R("R1", "in", "a", R)
    c.L("L1", "a", "out", L)
    c.C("C1", "out", "0", C)
    r = c.simulate(2e-8, 3e-4)
    ov = float(r["V(out)"].max() - 1.0)
    return Case("RLC step overshoot", math.exp(-math.pi * zeta / math.sqrt(1 - zeta ** 2)), ov, 0.01, "", f"zeta = {zeta:.3f}")


def _half_wave():
    c = pe.Circuit("hw")
    c.V("V1", "in", "0", Sine(100.0, 50.0))
    c.D("D1", "in", "out")
    c.R("R1", "out", "0", 100.0)
    r = c.simulate(1e-5, 0.1)
    return Case("Half-wave rectifier, mean", 100 / math.pi, float(r.last(0.04).mean("V(out)")), 0.01, "V", "Vpk / pi, ideal diode")


def _bridge():
    c = pe.Circuit("fw")
    c.V("V1", "a", "b", Sine(100.0, 50.0))
    c.R("Rg", "b", "0", 1e6)
    for n, (x, y) in {"D1": ("a", "out"), "D2": ("b", "out"), "D3": ("0", "a"), "D4": ("0", "b")}.items():
        c.D(n, x, y)
    c.R("RL", "out", "0", 100.0)
    r = c.simulate(1e-5, 0.1)
    return Case("Bridge rectifier, mean", 200 / math.pi, float(r.last(0.04).mean("V(out)")), 0.01, "V", "2 Vpk / pi")


def _three_phase():
    c = pe.Circuit("3ph")
    c.add(pe.ThreePhaseSource("Vs", "a", "b", "c", "n", 400.0, 50.0))
    c.R("Rn", "n", "0", 1e6)
    for ph in "abc":
        c.D(f"Dh{ph}", ph, "p")
        c.D(f"Dl{ph}", "m", ph)
    c.R("RL", "p", "m", 20.0)
    c.R("Rm", "m", "0", 1e6)
    r = c.simulate(1e-5, 0.1)
    w = r.last(0.04)
    return Case("Three-phase bridge, mean", 1.35 * 400.0, float((w["V(p)"] - w["V(m)"]).mean()), 0.01, "V", "1.35 Vll")


def _converter(top, vin, duty, ref):
    c = pe.Circuit(top)
    c.V("Vin", "in", "0", vin)
    c.add(pe.Constant("d", duty), pe.PWM("g", "d", 100e3))
    if top == "buck":
        c.S("Q", "in", "sw", "g")
        c.D("D", "0", "sw")
        c.L("L", "sw", "out", 100e-6)
    elif top == "boost":
        c.L("L", "in", "sw", 100e-6)
        c.S("Q", "sw", "0", "g")
        c.D("D", "sw", "out")
    else:
        c.S("Q", "in", "sw", "g")
        c.L("L", "sw", "0", 100e-6)
        c.D("D", "out", "sw")
    c.C("C", "out", "0", 100e-6)
    c.R("R", "out", "0", 10.0)
    r = c.simulate(50e-9, 12e-3, record_every=20)
    return Case(f"{top.capitalize()} CCM, Vout", ref, float(abs(r.last(0.2e-3).mean("V(out)"))), 0.01, "V",
                f"D = {duty}")


def _lowpass():
    R, C = 1e3, 1e-7
    c = pe.Circuit("lp")
    c.V("V1", "in", "0", 0.0, ac=1.0)
    c.R("R1", "in", "out", R)
    c.C("C1", "out", "0", C)
    fc = 1 / (2 * math.pi * R * C)
    ac = c.ac(np.logspace(1, 6, 400))
    return Case("RC low-pass -3 dB corner", fc, float(ac.bandwidth("V(out)")), 0.01, "Hz")


def _resonance():
    L, C = 1e-3, 1e-6
    c = pe.Circuit("rlc ac")
    c.V("V1", "in", "0", 0.0, ac=1.0)
    c.R("R1", "in", "a", 5.0)
    c.L("L1", "a", "b", L)
    c.C("C1", "b", "0", C)
    f = np.logspace(3, 5, 4000)
    ac = c.ac(f)
    i = np.abs(ac["I(V1)"])
    return Case("Series RLC resonance", 1 / (2 * math.pi * math.sqrt(L * C)), float(f[np.argmax(i)]), 0.01, "Hz")


def _diode_op():
    c = pe.Circuit("d")
    c.V("V1", "in", "0", 5.0)
    c.R("R1", "in", "a", 1e3)
    c.add(pe.PNDiode("D1", "a", "0", is_=1e-14, n=1.0))
    op = c.op()
    i = (5.0 - op["V(a)"]) / 1e3
    vt = 0.025852
    v_ref = vt * math.log(i / 1e-14 + 1)
    return Case("Shockley diode bias point", v_ref, float(op["V(a)"]), 0.01, "V", "V = n Vt ln(I/Is + 1)")


def _transformer():
    c = pe.Circuit("t")
    c.V("V1", "p", "0", Sine(100.0, 1000.0))
    c.T("T1", "p", "0", "s", "0", 0.5)
    c.R("RL", "s", "0", 100.0)
    r = c.simulate(1e-6, 5e-3)
    ratio = float(r.last(2e-3).max("V(s)") / r.last(2e-3).max("V(p)"))
    return Case("Transformer voltage ratio", 2.0, ratio, 0.02, "", "n = 0.5 -> 2:1 step-up? (secondary/primary = 1/n)")


def _loss_balance():
    c = pe.Circuit("buck")
    c.V("Vin", "in", "0", 48.0)
    c.S("Q1", "in", "sw", "g", ron=50e-3)
    c.D("D1", "0", "sw", vf=0.5)
    c.L("L1", "sw", "out", 100e-6)
    c.C("C1", "out", "0", 100e-6)
    c.R("RL", "out", "0", 5.0)
    c.add(pe.Constant("d", 0.3), pe.PWM("g", "d", 100e3))
    r = c.simulate(50e-9, 8e-3, record_every=20)
    rep = r.last(0.2e-3).loss_report(output="RL", input="Vin")
    p_in = rep.p_in
    return Case("Loss balance Pin = Pout + Ploss", p_in, rep.p_out + rep.device_loss + rep.p_storage, 0.03, "W", "after storage drift")


def _foster():
    from openpe.powerelec import devicelib
    dev = devicelib.get("SiC-1200V-40m")
    return Case("Foster Zth(inf) = sum of R", 0.36, dev.zth_at(5.0), 0.005, "K/W")


def _dc_motor():
    c = pe.Circuit("dcm")
    c.V("V1", "p", "0", 100.0)
    c.add(pe.DCMotor("M1", "p", "0", ra=1.0, la=1e-3, ke=0.5, j=0.01, t_load=0.0))
    r = c.simulate(1e-4, 4.0)
    return Case("DC motor no-load speed", 100.0 / 0.5, float(r["speed(M1)"][-1]), 0.02, "rad/s", "V / ke")


def _loadflow():
    from openpe.power import PowerSystem, load_flow
    ps = PowerSystem("lf", 100.0, 60.0)
    ps.add_bus("S", 110, "slack")
    ps.add_bus("L", 110)
    ps.add_utility("U", "S", 1e6, vset=1.0)
    ps.add_line("L1", "S", "L", 0.0, 0.1)
    ps.add_load("LD", "L", 50.0, 0.0)
    r = load_flow(ps)
    # lossless line, unity-pf load: P = V1 V2 sin(delta) / X
    d = math.radians(abs(r.bus("L").va))
    p_calc = r.bus("L").vm * r.bus("S").vm * math.sin(d) / 0.1 * 100.0
    return Case("Load flow: P = V1 V2 sin(d) / X", 50.0, p_calc, 0.005, "MW")


def _kcl():
    c = pe.Circuit("kcl")
    c.V("V1", "in", "0", 12.0)
    for k, r in enumerate((100.0, 220.0, 470.0)):
        c.R(f"R{k}", "in", "0", r)
    op = c.op()
    i = -float(op["I(V1)"])
    return Case("Parallel resistors, source current", 12 * (1 / 100 + 1 / 220 + 1 / 470), i, 1e-6, "A")


CASES = (_rc_step, _rlc_overshoot, _half_wave, _bridge, _three_phase,
         lambda: _converter("buck", 48.0, 0.25, 12.0), lambda: _converter("boost", 12.0, 0.5, 24.0),
         lambda: _converter("buckboost", 24.0, 0.4, 24.0 * 0.4 / 0.6), _lowpass, _resonance, _diode_op, _transformer,
         _loss_balance, _foster, _dc_motor, _loadflow, _kcl)


def run(verbose=False):
    rows = []
    for fn in CASES:
        try:
            case = fn()
        except Exception as exc:                       # a crashed case is a failed case, reported, not hidden
            case = Case(getattr(fn, "__name__", "case"), 1.0, float("nan"), 0.0, "", f"ERROR {type(exc).__name__}: {exc}")
        rows.append(case)
        if verbose:
            print(format_row(case))
    return rows


def format_row(c):
    return (f"{'PASS' if c.passed else 'FAIL'}  {c.name:<38} ref {c.reference:12.6g}  got {c.value:12.6g} {c.unit:<6}"
            f" err {100 * c.error:7.3f} % (tol {100 * c.tol:.2g} %)  {c.note}")


def report(rows):
    n = sum(c.passed for c in rows)
    return "\n".join([format_row(c) for c in rows] + [f"{n}/{len(rows)} cases within tolerance"])
