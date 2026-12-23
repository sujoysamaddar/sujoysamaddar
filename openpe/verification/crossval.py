"""Cross-simulator validation against ngspice.

    python -m openpe validate --ngspice          # or:  from openpe import crossval; crossval.report(crossval.run())

Every case is one circuit described twice: as an OpenPE circuit and as an ngspice netlist with the same components and parameters.
Both are simulated and the results compared: transient waveforms by the normalised RMS difference (RMS of the difference divided by
the peak-to-peak of the reference), operating points by the relative error of the node voltages, AC responses by the dB and degree
difference, and switching converters by their cycle averages and ripple (the two tools place switching edges differently, so sample-by-sample
comparison would be meaningless there).  ngspice is a separate program (``apt install ngspice``); the cases are skipped when it is not found.
Agreement shows the two solvers solve the same equations, not that either is right: pair it with ``python -m openpe validate`` (closed-form checks).

ngspice is invoked as a subprocess in batch mode on netlists written here; nothing of ngspice is bundled or linked.
"""
import math
import os
import re
import shutil
import subprocess
import tempfile
from dataclasses import dataclass

import numpy as np

import openpe as pe
from openpe.formats.netlist import parse
from openpe.core.units import parse_value
from openpe.core.waveforms import Sine


def ngspice_path():
    return shutil.which("ngspice")


def _run_ngspice(deck, commands, timeout=120):
    """Run ``deck`` (circuit lines, no .end) with the given .control commands; returns stdout and the work dir (kept for wrdata files)."""
    d = tempfile.mkdtemp(prefix="openpe_xsim_")
    path = os.path.join(d, "deck.cir")
    with open(path, "w") as f:
        f.write("openpe cross-validation\n" + deck.strip() + "\n.control\nset noaskquit\nset wr_singlescale\nset wr_vecnames\n"
                + commands.strip() + "\n.endc\n.end\n")
    r = subprocess.run([ngspice_path(), "-b", path], cwd=d, capture_output=True, text=True, timeout=timeout)
    if "Error" in r.stdout and "doAnalyses" in r.stdout:
        raise RuntimeError(f"ngspice failed:\n{r.stdout[-800:]}")
    return r.stdout, d


def _wrdata(d, name):
    """Parse a ``wrdata`` file with a shared scale column and a vector-name header."""
    with open(os.path.join(d, name)) as f:
        head = f.readline().split()
        rows = [list(map(float, ln.split())) for ln in f if ln.strip()]
    arr = np.array(rows)
    return head, arr


@dataclass
class XCase:
    name: str
    kind: str                       # "tran" | "op" | "ac" | "avg"
    metric: float
    tol: float
    unit: str = ""
    note: str = ""

    @property
    def passed(self):
        return self.metric <= self.tol


def _nrmse(t_ref, y_ref, t, y):
    yi = np.interp(t_ref, t, y)
    span = max(float(np.ptp(y_ref)), 1e-12)
    return float(np.sqrt(np.mean((yi - y_ref) ** 2)) / span)


# ----------------------------------------------------------------------------------------------------- cases
def case_rc_step():
    deck = "V1 in 0 PULSE(0 5 0 1n 1n 1 2)\nR1 in out 1k\nC1 out 0 1u\n.tran 1u 4m"
    _, d = _run_ngspice(deck, "run\nwrdata o.txt v(out)")
    head, a = _wrdata(d, "o.txt")
    c = pe.Circuit("rc")
    c.V("V1", "in", "0", 5.0)
    c.R("R1", "in", "out", 1e3)
    c.C("C1", "out", "0", 1e-6)
    r = c.simulate(1e-6, 4e-3)
    return XCase("RC step response", "tran", _nrmse(a[:, 0], a[:, 1], r.t, r["V(out)"]), 5e-3, "NRMSE")


def case_rlc_ring():
    deck = "V1 in 0 PULSE(0 1 0 1n 1n 1 2)\nR1 in a 20\nL1 a out 1m\nC1 out 0 1u\n.tran 0.2u 0.5m"
    _, d = _run_ngspice(deck, "run\nwrdata o.txt v(out)")
    head, a = _wrdata(d, "o.txt")
    c = pe.Circuit("rlc")
    c.V("V1", "in", "0", 1.0)
    c.R("R1", "in", "a", 20.0)
    c.L("L1", "a", "out", 1e-3)
    c.C("C1", "out", "0", 1e-6)
    r = c.simulate(0.2e-6, 0.5e-3)
    return XCase("series RLC ringing (zeta 0.32)", "tran", _nrmse(a[:, 0], a[:, 1], r.t, r["V(out)"]), 1e-2, "NRMSE")


def case_diode_rectifier():
    deck = ("V1 in 0 SIN(0 10 1k)\nD1 in out DM\nC1 out 0 10u\nR1 out 0 1k\n.model DM D(IS=1e-12 N=1.2 RS=1)\n.tran 1u 6m")
    _, d = _run_ngspice(deck, "run\nwrdata o.txt v(out)")
    head, a = _wrdata(d, "o.txt")
    nl = parse("V1 in 0 SIN(0 10 1k)\nD1 in out is=1e-12 n=1.2 rs=1\nC1 out 0 10u\nR1 out 0 1k\n.tran 1u 6m\n")
    r = nl.run()
    m = a[:, 0] > 2e-3
    return XCase("diode peak rectifier (PN model, Rs)", "tran", _nrmse(a[m, 0], a[m, 1], r.t, r["V(out)"]), 2e-2, "NRMSE")


def case_bjt_bias():
    deck = ("VCC vcc 0 12\nRB1 vcc b 47k\nRB2 b 0 10k\nRC vcc c 2.2k\nRE e 0 470\nQ1 c b e QN\n.model QN NPN(IS=1e-15 BF=150)\n")
    out, _ = _run_ngspice(deck, "op\nprint v(c) v(b) v(e)")
    ref = {k.lower(): float(v) for k, v in re.findall(r"(v\(\w+\))\s*=\s*([-+0-9.eE]+)", out)}
    nl = parse("VCC vcc 0 12\nRB1 vcc b 47k\nRB2 b 0 10k\nRC vcc c 2.2k\nRE e 0 470\nQ1 c b e NPN is=1e-15 bf=150\n.op\n")
    op = nl.op()
    err = max(abs(op[f"V({n})"] - ref[f"v({n})"]) / abs(ref[f"v({n})"]) for n in "cbe")
    return XCase("BJT bias network (Ebers-Moll vs Gummel-Poon, no Early / knee)", "op", float(err), 1e-2, "rel. error")


def case_bjt_early():
    deck = ("VCC vcc 0 12\nIB 0 b 20u\nRC vcc c 3k\nQ1 c b 0 QN\n.model QN NPN(IS=2e-15 BF=120 VAF=60)\n")
    out, _ = _run_ngspice(deck, "op\nprint v(c) v(b)")
    ref = {k.lower(): float(v) for k, v in re.findall(r"(v\(\w+\))\s*=\s*([-+0-9.eE]+)", out)}
    nl = parse("VCC vcc 0 12\nIB 0 b 20u\nRC vcc c 3k\nQ1 c b 0 NPN is=2e-15 bf=120 vaf=60\n.op\n")
    op = nl.op()
    err = max(abs(op[f"V({n})"] - ref[f"v({n})"]) / abs(ref[f"v({n})"]) for n in "cb")
    return XCase("BJT with Early effect (VAF = 60 V), current-biased", "op", float(err), 1e-2, "rel. error")


def case_three_phase_bridge():
    deck = ("VA a 0 SIN(0 326.6 50)\nVB b 0 SIN(0 326.6 50 0 0 -120)\nVC c 0 SIN(0 326.6 50 0 0 120)\n"
            "DAH a p DM\nDBH b p DM\nDCH c p DM\nDAL m a DM\nDBL m b DM\nDCL m c DM\nRL p m 20\nRM m 0 1meg\n"
            ".model DM D(IS=1e-12 N=1 RS=0.05)\n.tran 20u 80m")
    _, d = _run_ngspice(deck, "run\nwrdata o.txt v(p,m)")
    head, a = _wrdata(d, "o.txt")
    m = a[:, 0] > 40e-3
    trap = np.trapezoid if hasattr(np, "trapezoid") else np.trapz
    ref = float(trap(a[m, 1], a[m, 0]) / (a[m, 0][-1] - a[m, 0][0]))
    c = pe.Circuit("3ph")
    for ph, sh in zip("abc", (0.0, -120.0, 120.0)):
        c.V(f"V{ph}", ph, "0", Sine(326.6, 50.0, sh))
    for ph in "abc":
        c.add(pe.PNDiode(f"Dh{ph}", ph, "p", is_=1e-12, n=1.0, rs=0.05))
        c.add(pe.PNDiode(f"Dl{ph}", "m", ph, is_=1e-12, n=1.0, rs=0.05))
    c.R("RL", "p", "m", 20.0)
    c.R("RM", "m", "0", 1e6)
    r = c.simulate(20e-6, 80e-3)
    w = r.last(40e-3)
    ours = float((w["V(p)"] - w["V(m)"]).mean())
    return XCase("three-phase diode bridge, mean DC voltage", "avg", abs(ours - ref) / ref, 5e-3, "rel. error")


def case_mosfet_bias():
    deck = ("VDD vdd 0 10\nVG g 0 3\nRD vdd d 1k\nM1 d g 0 0 MN\n.model MN NMOS(LEVEL=1 VTO=1.5 KP=2e-3 LAMBDA=0.02)\n.op")
    out, _ = _run_ngspice(deck, "op\nprint v(d)")
    ref = float(re.search(r"v\(d\)\s*=\s*([-+0-9.eE]+)", out).group(1))
    nl = parse("VDD vdd 0 10\nVG g 0 3\nRD vdd d 1k\nM1 d g 0 NMOS vto=1.5 kp=2e-3 lambda=0.02\n.op\n")
    v = nl.op()["V(d)"]
    return XCase("MOSFET level-1 bias (square law, lambda)", "op", abs(v - ref) / abs(ref), 5e-3, "rel. error")


def case_ac_lowpass():
    deck = "V1 in 0 DC 0 AC 1\nR1 in a 1k\nC1 a out 0.1u\nR2 out 0 2k\nC2 out 0 0.05u\n.ac dec 20 10 1meg"
    _, d = _run_ngspice(deck, "run\nwrdata o.txt vdb(out) vp(out)")
    head, a = _wrdata(d, "o.txt")
    c = pe.Circuit("ac")
    c.V("V1", "in", "0", 0.0, ac=1.0)
    c.R("R1", "in", "a", 1e3)
    c.C("C1", "a", "out", 0.1e-6)
    c.R("R2", "out", "0", 2e3)
    c.C("C2", "out", "0", 0.05e-6)
    ac = c.ac(a[:, 0])
    db_err = float(np.max(np.abs(ac.mag_db("V(out)") - a[:, 1])))
    ph_err = float(np.max(np.abs(ac.phase_deg("V(out)") - np.degrees(a[:, 2]))))
    return XCase("AC response of an RC network (worst of dB, degrees)", "ac", max(db_err, ph_err / 10.0), 0.05, "dB (or deg/10)")


def case_vcvs_amplifier_ac():
    deck = "V1 in 0 DC 0 AC 1\nR1 in m 1k\nR2 m out 9k\nE1 out 0 0 m 1e5\n.ac dec 10 10 1meg"
    _, d = _run_ngspice(deck, "run\nwrdata o.txt vdb(out)")
    head, a = _wrdata(d, "o.txt")
    c = pe.Circuit("inv")
    c.V("V1", "in", "0", 0.0, ac=1.0)
    c.R("R1", "in", "m", 1e3)
    c.R("R2", "m", "out", 9e3)
    c.E("E1", "out", "0", "0", "m", 1e5)
    ac = c.ac(a[:, 0])
    return XCase("inverting amplifier with finite-gain VCVS", "ac", float(np.max(np.abs(ac.mag_db("V(out)") - a[:, 1]))), 0.01, "dB")


def _buck_pair(duty, L, R, label, tol_v, tol_i, f=100e3, vin=48.0):
    deck = (f"VIN in 0 {vin}\nVC ctrl 0 PULSE(0 5 {(0.5 - duty / 2) / f} 10n 10n {duty / f - 20e-9} {1 / f})\nS1 in sw ctrl 0 SWM\n"
            f"D1 0 sw DM\nL1 sw out {L}\nC1 out 0 100u\nR1 out 0 {R}\n"
            ".model SWM SW(RON=1m ROFF=1e9 VT=2.5 VH=0)\n.model DM D(IS=1e-12 N=1 RS=0.01)\n"
            f".tran 20n 6m")
    _, d = _run_ngspice(deck, "run\nwrdata o.txt v(out) i(l1)")
    head, a = _wrdata(d, "o.txt")
    m = a[:, 0] > 6e-3 - 0.3e-3
    tw = a[m, 0]
    trap = np.trapezoid if hasattr(np, "trapezoid") else np.trapz
    ref_v = float(trap(a[m, 1], tw) / (tw[-1] - tw[0]))            # ngspice writes its own (non-uniform) time points: weight by time
    ref_i = float(trap(a[m, 2], tw) / (tw[-1] - tw[0]))
    ref_rip = float(np.ptp(a[m, 2]))
    c = pe.Circuit("buck")
    c.V("Vin", "in", "0", vin)
    c.S("Q", "in", "sw", "g", ron=1e-3)
    c.add(pe.PNDiode("D1", "0", "sw", is_=1e-12, n=1.0, rs=0.01))
    c.L("L", "sw", "out", parse_value(L))
    c.C("C", "out", "0", 100e-6)
    c.R("R", "out", "0", R)
    c.add(pe.Constant("d", duty), pe.PWM("g", "d", f))
    r = c.simulate(0.25e-6, 6e-3, adaptive=True)
    w = r.last(0.3e-3)
    ev = abs(w["V(out)"].mean() - ref_v) / ref_v
    ei = abs(w["I(L)"].mean() - ref_i) / max(abs(ref_i), 1e-9)
    er = abs(float(np.ptp(w["I(L)"])) - ref_rip) / max(ref_rip, 1e-9)
    return [XCase(f"{label}: mean output voltage", "avg", float(ev), tol_v, "rel. error"),
            XCase(f"{label}: mean inductor current", "avg", float(ei), tol_i, "rel. error"),
            XCase(f"{label}: inductor ripple", "avg", float(er), 0.08, "rel. error")]


def case_buck_ccm():
    return _buck_pair(0.4, "100u", 6.0, "buck, CCM", 0.01, 0.015)


def case_buck_dcm():
    return _buck_pair(0.13, "10u", 10.0, "buck, DCM", 0.02, 0.03)


def case_coupled_inductors():
    deck = ("V1 p 0 SIN(0 10 10k)\nRs p a 1\nL1 a 0 1m\nL2 s 0 4m\nK1 L1 L2 0.98\nRL s 0 100\n.tran 0.1u 0.6m")
    _, d = _run_ngspice(deck, "run\nwrdata o.txt v(s)")
    head, a = _wrdata(d, "o.txt")
    nl = parse("V1 p 0 SIN(0 10 10k)\nRs p a 1\nK1 a 0 s 0 1m 4m 0.98\nRL s 0 100\n.tran 0.1u 0.6m\n")
    r = nl.run()
    m = a[:, 0] > 0.2e-3
    return XCase("coupled inductors (k = 0.98), secondary voltage", "tran", _nrmse(a[m, 0], a[m, 1], r.t, r["V(s)"]), 2e-2, "NRMSE")


CASES = (case_rc_step, case_rlc_ring, case_diode_rectifier, case_bjt_bias, case_bjt_early, case_three_phase_bridge, case_mosfet_bias, case_ac_lowpass,
         case_vcvs_amplifier_ac, case_buck_ccm, case_buck_dcm, case_coupled_inductors)


def run(verbose=False):
    """Run every case; returns a list of :class:`XCase` (a case that crashes is returned as a failure with the error in ``note``)."""
    if ngspice_path() is None:
        raise RuntimeError("ngspice not found on PATH (apt install ngspice)")
    rows = []
    for fn in CASES:
        try:
            res = fn()
            res = res if isinstance(res, list) else [res]
        except Exception as exc:
            res = [XCase(fn.__name__, "error", math.inf, 0.0, "", f"ERROR {type(exc).__name__}: {str(exc)[:120]}")]
        for r in res:
            rows.append(r)
            if verbose:
                print(format_row(r))
    return rows


def format_row(c):
    return f"{'PASS' if c.passed else 'FAIL'}  {c.name:<62} {c.metric:10.4g} {c.unit:<14} (tol {c.tol:g})  {c.note}"


def report(rows):
    n = sum(c.passed for c in rows)
    return "\n".join([format_row(c) for c in rows] + [f"{n}/{len(rows)} cases agree with ngspice within tolerance"])
