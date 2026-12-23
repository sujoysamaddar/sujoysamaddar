"""Grid-connected single-phase inverter (full bridge, L or LCL filter, PR current control, SOGI synchronisation).

    from openpe import gridtie
    c = gridtie.single_phase_inverter(vdc=400, vgrid=230, f=50.0, p_ref=2000.0, q_ref=0.0, lf=2e-3)
    res = c.simulate(dt=0.4e-6, t_end=0.12)
    w = res.last(0.04)
    w.thd("I(Lf)", 50.0, cycles=2)        # current THD
    gridtie.injected_power(w)             # P and Q at the grid

The controller reads the grid voltage and the inverter current, builds the in-phase and quadrature reference from a
SOGI (so no frequency-locked oscillator is needed beyond f0), and tracks it with a proportional-resonant regulator
plus grid-voltage feed-forward.  ``p_ref`` and ``q_ref`` are the real and reactive power to inject (W, var); change
them at run time with ``c.at(t, "p_cmd", value)``.  ``lcl=True`` adds the grid-side inductor and a filter capacitor
(passive damping resistor ``rd``): the loop then regulates the inverter-side current, which works with the
default values; tune ``kp`` / ``kr`` for others.
"""
import math

import numpy as np

from ..controls import blocks as ctl
from ..core.circuit import Circuit
from ..core.waveforms import Sine


def single_phase_inverter(vdc=400.0, vgrid=230.0, f=50.0, p_ref=2000.0, q_ref=0.0, lf=2e-3, rl=0.05, fsw=10e3,
                          kp=None, kr=None, ff=True, lcl=False, lg=0.5e-3, cf=2e-6, rd=1.0, zg=0.0):
    """Build the circuit.  ``zg`` is an optional grid inductance (H) in series with the ideal grid (weak-grid study)."""
    c = Circuit("Single-phase grid-tied inverter")
    vpk = vgrid * math.sqrt(2.0)
    c.V("Vdc", "p", "0", vdc)
    for leg, nd in (("A", "a"), ("B", "b")):
        c.S(f"Sh{leg}", "p", nd, f"gh{leg}", ron=20e-3, body_diode=True)
        c.S(f"Sl{leg}", nd, "0", f"gl{leg}", ron=20e-3, body_diode=True)
    # filter: a - Lf - x ... b returns to the grid neutral through "0"
    c.R("Rlf", "a", "ax", rl)
    c.L("Lf", "ax", "x", lf)
    c.R("Rb", "b", "gn", 1e-3)
    c.R("Rref", "gn", "0", 1e6)
    if lcl:
        c.R("Rd", "x", "xc", rd)
        c.C("Cf", "xc", "gn", cf)
        c.L("Lg", "x", "g0", lg)
    else:
        c.R("Rx", "x", "g0", 1e-4)
    if zg:
        c.L("Lgrid", "g0", "g", zg)
    else:
        c.R("Rg", "g0", "g", 1e-4)
    c.V("Vg", "gs", "gn", Sine(vpk, f))
    c.R("Rgs", "gs", "g", 1e-4)
    kp = kp if kp is not None else lf * 2 * math.pi * 400.0
    kr = kr if kr is not None else kp * 100.0
    ipk_per_w = 2.0 / vpk                                    # i_pk = 2 P / Vpk
    c.add(
        ctl.CurrentSensor("ig", "Lf"), ctl.VoltageSensor("vg", "g", "gn"),
        ctl.SOGI("va", "vb_q", "vg", f),
        ctl.Constant("p_cmd", p_ref), ctl.Constant("q_cmd", q_ref),
        ctl.Gain("ip", "p_cmd", ipk_per_w), ctl.Gain("iq", "q_cmd", ipk_per_w),
        ctl.Gain("va_n", "va", 1.0 / vpk), ctl.Gain("vb_n", "vb_q", 1.0 / vpk),
        ctl.Product("ref_p", ["ip", "va_n"]), ctl.Product("ref_q", ["iq", "vb_n"]),
        ctl.Sum("iref", ["ref_p", "ref_q"], "++"),                    # vb_q lags va by 90 degrees: +Q means lagging current
        ctl.Sum("ierr", ["iref", "ig"], "+-"),
        ctl.PR("vpr", "ierr", kp=kp, kr=kr, f0=f, fc=2.0),
    )
    if ff:
        c.add(ctl.Sum("vcmd", ["vpr", "vg"], "++"))
    else:
        c.add(ctl.Gain("vcmd", "vpr", 1.0))
    c.add(
        ctl.Gain("dm", "vcmd", 0.5 / vdc), ctl.Constant("half", 0.5),
        ctl.Sum("dA", ["half", "dm"], "++"), ctl.Sum("dB", ["half", "dm"], "+-"),
        ctl.Limiter("dAl", "dA", 0.0, 1.0), ctl.Limiter("dBl", "dB", 0.0, 1.0),
        ctl.PWM("ghA", "dAl", fsw, out_comp="glA"), ctl.PWM("ghB", "dBl", fsw, out_comp="glB"),
    )
    return c


def injected_power(res, f=50.0, cycles=2):
    """(P, Q) in W / var delivered to the grid, from the fundamental of V(g) and I(Lf) over the record."""
    t = res.t
    T = cycles / f
    m = t >= t[-1] - T
    tt = t[m]
    v = res["V(g,gn)"][m]
    i = res["I(Lf)"][m]
    w = 2 * math.pi * f
    s, c_ = np.sin(w * tt), np.cos(w * tt)
    n = len(tt)
    vs, vc = 2 * np.sum(v * s) / n, 2 * np.sum(v * c_) / n
    is_, ic = 2 * np.sum(i * s) / n, 2 * np.sum(i * c_) / n
    p = 0.5 * (vs * is_ + vc * ic)
    q = 0.5 * (vc * is_ - vs * ic)                  # positive: current lags the voltage (inductive)
    return float(p), float(q)
