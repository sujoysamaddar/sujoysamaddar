"""Power-converter topology library: design equations, stress and loss estimates, and runnable netlists.

    d = design("boost", vin=12, vout=24, iout=2.0, fsw=100e3)          # ripple 30 %, 1 % output ripple, MOSFET and Schottky defaults
    print(d.to_text())                                                  # duty, L, C, switch / diode stress, mode, estimated efficiency
    text = d.netlist(control="auto")                                    # closed loop: a compensator designed on the averaged model
    res = d.run(control="open")                                         # simulate at switching level, returns the Results
    d.efficiency_curve([0.2, 0.5, 1.0, 2.0])                            # estimated efficiency against load

Topologies (``TOPOLOGIES``):
  buck, boost, buckboost (inverting), sepic, cuk, flyback   DC-DC, hard switched; voltage-mode closed loops from an averaged model for the first three
                                                            and a slow integral loop for the others
  llc          half-bridge LLC series-resonant converter designed with the first-harmonic approximation (gain against frequency)
  dab          dual active bridge: phase-shift power transfer between two full bridges and a series inductor
  inverter     single-phase full-bridge inverter, unipolar sinusoidal PWM, LC output filter
  inverter3    three-phase two-level inverter, sinusoidal PWM, LC filter, star load

The designs are first-pass sizing from textbook equations (ideal waveforms, one operating point); the netlists let you check and refine them by
simulation.  ``control="open"`` runs with the computed duty ratio.  Parasitics (inductor and capacitor resistance, switch on-resistance, diode drop)
are included in the netlists and the efficiency estimate.
"""
import math
from dataclasses import dataclass, field

import numpy as np

from . import smallsignal as ss

TOPOLOGIES = ("buck", "boost", "buckboost", "sepic", "cuk", "flyback", "llc", "dab", "inverter", "inverter3")
DEVICE_DEFAULTS = {"rds": 15e-3, "qg": 25e-9, "vgs": 10.0, "coss": 250e-12, "tr": 12e-9, "tf": 10e-9, "vf": 0.5, "rd": 10e-3, "qrr": 0.0}


def _fmt(v):
    return f"{v:.6g}"


@dataclass
class ConverterDesign:
    topology: str
    spec: dict                    # the requirements as given
    duty: float                   # steady-state duty ratio (or phase shift in cycles for dab, modulation index for inverters)
    parts: dict                   # component values
    stress: dict                  # peak / rms currents and voltage stresses
    mode: str                     # "CCM", "DCM" or a description
    device: dict = field(default_factory=dict)
    notes: list = field(default_factory=list)
    model: object = None          # smallsignal.AveragedModel when the topology has one

    # ---- text
    def to_text(self):
        s, p = self.spec, self.parts
        out = [f"{self.topology}: {s['vin']:g} V -> {s['vout']:g} V, {s['iout']:g} A ({s['vout'] * s['iout']:.1f} W), {s['fsw'] / 1e3:g} kHz, {self.mode}",
               f"duty {self.duty:.3f}" if self.topology not in ("inverter", "inverter3", "dab", "llc") else f"operating point {self.duty:.3f}"]
        out.append("components: " + ", ".join(f"{k} = {_eng(v)}" for k, v in p.items()))
        out.append("stress: " + ", ".join(f"{k} = {v:.3g}" for k, v in self.stress.items()))
        e = self.efficiency(s["iout"])
        out.append("estimated losses at full load: " + ", ".join(f"{k} {v:.2f} W" for k, v in e["losses"].items()) + f"; efficiency {100 * e['efficiency']:.1f} %")
        if self.model is not None:
            out.append(self.model.to_text())
        out += [f"note: {n}" for n in self.notes]
        return "\n".join(out)

    # ---- losses
    def efficiency(self, iout):
        """Loss breakdown and efficiency at load current ``iout`` (first-order: conduction, switching, gate drive, reverse recovery, magnetics)."""
        return _losses(self, iout)

    def efficiency_curve(self, currents):
        return [(float(i), self.efficiency(float(i))["efficiency"]) for i in currents]

    # ---- simulation
    def netlist(self, control="open", tstop=None, dt=None, **kw):
        return _NETLISTS[self.topology](self, control, tstop, dt, **kw)

    def run(self, control="open", tstop=None, dt=None, **kw):
        from ..formats.netlist import parse
        r = parse(self.netlist(control, tstop, dt, **kw)).run()
        return r if hasattr(r, "data") else r[0]


def _eng(v):
    for m, p in ((1e-12, "p"), (1e-9, "n"), (1e-6, "u"), (1e-3, "m"), (1, ""), (1e3, "k"), (1e6, "M")):
        if abs(v) < m * 1000 or p == "M":
            return f"{v / m:.4g}{p}"
    return f"{v:.4g}"


def _attach_model(d, vo_model, L, C, R, rtot, **parts):
    """Average the converter (conduction losses as series resistance, ideal diode drop added to the target) and take its duty ratio and transfer functions."""
    try:
        d.model = ss.averaged_model(d.topology, d.spec["vin"], vo_model, L, C, R, rl=rtot, **parts)
        d.duty = d.model.duty
    except ValueError:
        d.model = None
    return d


def design(topology, vin, vout, iout, fsw, ripple_i=0.3, ripple_v=0.01, rl=None, rc=0.0, **device):
    """Size a converter.  ``vin`` and ``vout`` in volts (the output is a magnitude for the inverting types; for the inverters ``vout`` is the RMS output
    and ``vin`` the DC link), ``iout`` the load current (RMS for the inverters), ``fsw`` the switching frequency.  ``ripple_i`` is the peak-to-peak inductor
    current ripple as a fraction of the average inductor current, ``ripple_v`` the output ripple as a fraction of ``vout``; ``rl`` the inductor resistance
    (default 0.3 % of the load resistance), ``rc`` the capacitor ESR.  Device parameters (rds, vf, rd, qg, coss, tr, tf, qrr ...) override the defaults."""
    if topology not in TOPOLOGIES:
        raise ValueError(f"unknown topology {topology!r}; choose from {', '.join(TOPOLOGIES)}")
    if min(vin, vout, iout, fsw) <= 0:
        raise ValueError("vin, vout, iout and fsw must be positive")
    dev = dict(DEVICE_DEFAULTS)
    dev.update(device)
    spec = {"vin": vin, "vout": vout, "iout": iout, "fsw": fsw, "ripple_i": ripple_i, "ripple_v": ripple_v}
    R = vout / iout
    rl = 0.003 * R if rl is None else rl
    if topology in ("buck", "boost", "buckboost"):
        if topology == "buck" and vout >= vin:
            raise ValueError("a buck converter needs vout below vin")
        if topology == "boost" and vout <= vin:
            raise ValueError("a boost converter needs vout above vin")
        d0 = ss.duty_ideal(topology, vin, vout)
        i_l = iout if topology == "buck" else iout / (1 - d0)
        di = ripple_i * i_l
        if topology == "buck":
            L = (vin - vout) * d0 / (fsw * di)
            C = di / (8 * fsw * ripple_v * vout)
            i_sw_rms = i_l * math.sqrt(d0)
            vds = vin
            i_d_avg = iout * (1 - d0)
        else:
            L = vin * d0 / (fsw * di)
            C = iout * d0 / (fsw * ripple_v * vout)
            i_sw_rms = i_l * math.sqrt(d0)
            vds = vout if topology == "boost" else vin + vout
            i_d_avg = iout
        if rc > 0:                                                     # ESR ripple: make sure it does not dominate
            C = max(C, 1.0 / (2 * math.pi * fsw * rc) * 0.5)
        crit = ss.critical_inductance(topology, vin, vout, iout, fsw)
        mode = "CCM" if L >= crit else "DCM"
        model = None
        rtot = rl + dev["rds"] * d0 + dev["rd"] * (1 - d0)             # conduction resistance seen by the inductor current
        vm = vout + dev["vf"] * ((1 - d0) if topology == "buck" else 1.0)  # the model has ideal diodes: ask for the voltage the diode drop takes away
        try:
            model = ss.averaged_model(topology, vin, vm, L, C, R, rl=rtot, rc=rc)
        except ValueError:
            pass
        parts = {"L": L, "C": C, "rl": rl, "rc": rc}
        stress = {"duty_ideal": d0, "iL_avg": i_l, "iL_peak": i_l + di / 2, "iL_rms": math.sqrt(i_l ** 2 + di ** 2 / 12), "i_switch_rms": i_sw_rms,
                  "v_switch": vds, "i_diode_avg": i_d_avg, "v_diode": vds}
        return ConverterDesign(topology, spec, model.duty if model else d0, parts, stress, mode, dev, model=model)
    if topology == "sepic":
        d0 = vout / (vin + vout)
        i_in = vout * iout / vin
        di1 = ripple_i * i_in
        L1 = vin * d0 / (fsw * di1)
        di2 = ripple_i * iout
        L2 = vin * d0 / (fsw * di2)
        Cs = iout * d0 / (fsw * 0.05 * vin)                         # coupling capacitor: 5 % ripple on its Vin voltage
        C = iout * d0 / (fsw * ripple_v * vout)
        stress = {"duty_ideal": d0, "iL1_avg": i_in, "iL2_avg": iout, "i_switch_peak": i_in + iout + (di1 + di2) / 2, "v_switch": vin + vout,
                  "v_diode": vin + vout, "i_diode_avg": iout, "v_cs": vin}
        dd = ConverterDesign("sepic", spec, d0, {"L1": L1, "L2": L2, "Cs": Cs, "C": C, "rl": rl, "rc": rc}, stress, "CCM", dev)
        return _attach_model(dd, vout + dev["vf"] + dev["rd"] * iout, L1, C, R, rl + dev["rds"] * d0 + dev["rd"] * (1 - d0), L2=L2, Cs=Cs)
    if topology == "cuk":
        d0 = vout / (vin + vout)
        i_in = vout * iout / vin
        di1 = ripple_i * i_in
        L1 = vin * d0 / (fsw * di1)
        L2 = vin * d0 / (fsw * ripple_i * iout)
        C1 = iout * d0 / (fsw * 0.05 * (vin + vout))
        C = ripple_i * iout / (8 * fsw * ripple_v * vout)
        stress = {"duty_ideal": d0, "iL1_avg": i_in, "iL2_avg": iout, "i_switch_peak": i_in + iout + (di1 + ripple_i * iout) / 2, "v_switch": vin + vout,
                  "v_diode": vin + vout, "i_diode_avg": i_in + iout - i_in * d0 - iout * d0, "v_c1": vin + vout}
        dd = ConverterDesign("cuk", spec, d0, {"L1": L1, "C1": C1, "L2": L2, "C": C, "rl": rl, "rc": rc}, stress, "CCM",
                             dev, notes=["the output is negative with respect to ground"])
        return _attach_model(dd, vout + dev["vf"] + dev["rd"] * iout, L1, C, R, rl + dev["rds"] * d0 + dev["rd"] * (1 - d0), L2=L2, C1=C1)
    if topology == "flyback":
        d0 = 0.45
        n = vin * d0 / ((vout + dev["vf"]) * (1 - d0))                       # Np / Ns
        p_out = vout * iout
        i_pk_avg = p_out / (0.85 * vin * d0)                                   # average primary current while the switch is on
        dip = ripple_i * 2 * i_pk_avg
        Lm = vin * d0 / (fsw * dip)
        C = iout * d0 / (fsw * ripple_v * vout)
        stress = {"duty_ideal": d0, "turns_ratio_np_ns": n, "i_primary_peak": i_pk_avg + dip / 2, "v_switch": vin + n * (vout + dev["vf"]),
                  "v_diode": vout + vin / n, "i_diode_peak": (i_pk_avg + dip / 2) * n}
        dd = ConverterDesign("flyback", spec, d0, {"Lm": Lm, "n": n, "C": C, "rc": rc}, stress, "CCM",
                             dev, notes=["leakage inductance is not included; add a clamp or snubber in a real design"])
        return _attach_model(dd, vout + dev["vf"], Lm, C, R, rl + dev["rds"] * d0 * 0.0, n=n)
    if topology == "llc":
        return _design_llc(spec, dev, ripple_v, rc)
    if topology == "dab":
        return _design_dab(spec, dev, ripple_v)
    if topology in ("inverter", "inverter3"):
        return _design_inverter(topology, spec, dev, ripple_i, ripple_v)
    raise AssertionError(topology)


# ------------------------------------------------------------------------------------ resonant and bridge converters
def llc_gain(fn, ln, q):
    """First-harmonic-approximation voltage gain of the LLC resonant tank: fn = fs / fr, ln = Lm / Lr, q = Zr / Rac."""
    fn = np.asarray(fn, float)
    a = (1.0 + 1.0 / ln * (1.0 - 1.0 / fn ** 2)) ** 2
    b = (q * (fn - 1.0 / fn)) ** 2
    return 1.0 / np.sqrt(a + b)


def _design_llc(spec, dev, ripple_v, rc):
    vin, vout, iout, fsw = spec["vin"], spec["vout"], spec["iout"], spec["fsw"]
    fr = fsw
    n = vin / (2.0 * vout)                                           # half bridge applies vin/2 to the tank: unity gain at resonance
    rl = vout / iout
    rac = 8.0 * n * n / (math.pi ** 2) * rl                          # load reflected through the transformer and the rectifier, first harmonic
    q = 0.4
    ln = 6.0
    zr = q * rac
    Lr = zr / (2 * math.pi * fr)
    Cr = 1.0 / (2 * math.pi * fr * zr)
    Lm = ln * Lr
    C = iout / (2 * math.sqrt(3) * fsw * ripple_v * vout) * 1.5
    stress = {"turns_ratio_np_ns": n, "fr_khz": fr / 1e3, "Q": q, "Ln": ln, "gain_at_resonance": float(llc_gain(1.0, ln, q)),
              "v_switch": vin, "i_resonant_rms": math.pi / (2 * math.sqrt(2)) * iout / n,
              "v_cr_peak": math.sqrt(2) * (math.pi / (2 * math.sqrt(2)) * iout / n) * zr}
    notes = ["gain against frequency from the first-harmonic approximation; run `design.gain_curve()`",
             "the output rectifier is a diode full bridge on a single secondary winding"]
    return ConverterDesign("llc", spec, 1.0, {"Lr": Lr, "Cr": Cr, "Lm": Lm, "n": n, "C": C}, stress, "resonant (fs = fr)", dev, notes=notes)


def _design_dab(spec, dev, ripple_v):
    vin, vout, iout, fsw = spec["vin"], spec["vout"], spec["iout"], spec["fsw"]
    n = vin / vout                                                    # Np / Ns for unity voltage ratio
    p = vout * iout
    phi = math.pi / 6                                                 # design the inductance for 30 degrees of phase shift at full load
    L = vin * (n * vout) * phi * (math.pi - phi) / (2 * math.pi ** 2 * fsw * p)          # referred to the primary
    C = iout / (2 * fsw * ripple_v * vout) * 0.5
    i_pk = vin * phi / (2 * math.pi * fsw * L) + p / vin * 0.2                          # peak of the trapezoidal inductor current (approximate)
    stress = {"phase_shift_deg": math.degrees(phi), "turns_ratio_np_ns": n, "v_switch": vin, "i_inductor_peak": i_pk, "p_rated": p}
    return ConverterDesign("dab", spec, phi / (2 * math.pi), {"L": L, "n": n, "C": C}, stress, "phase-shift modulation", dev,
                           notes=["the duty entry is the phase shift in cycles; power = Vin n Vout phi (pi - phi) / (2 pi^2 fsw L) referred to the primary"])


def _design_inverter(topology, spec, dev, ripple_i, ripple_v):
    vdc, vrms, irms, fsw = spec["vin"], spec["vout"], spec["iout"], spec["fsw"]
    f0 = spec.get("f0", 50.0)
    vpk = vrms * math.sqrt(2)
    three = topology == "inverter3"
    m = vpk / (vdc / 2.0) if three else vpk / vdc
    if m > 1.0:
        raise ValueError(f"the DC link ({vdc:g} V) is too low for {vrms:g} V rms: modulation index {m:.2f} > 1")
    sw = fsw if not three else fsw
    ipk = irms * math.sqrt(2)
    di = ripple_i * ipk
    ueff = vdc / 2.0 if three else vdc
    Lf = ueff / (4.0 * sw * di) if not three else vdc / (6.0 * sw * di)         # approximate peak ripple of the unipolar / three-phase modulation
    fc = max(f0 * 5, sw / 12.0)
    Cf = 1.0 / ((2 * math.pi * fc) ** 2 * Lf)
    parts = {"Lf": Lf, "Cf": Cf, "R_load": vrms / irms}
    stress = {"modulation_index": m, "v_switch": vdc, "i_switch_peak": ipk + di / 2, "filter_corner_hz": 1.0 / (2 * math.pi * math.sqrt(Lf * Cf)), "i_ripple_pp": di}
    return ConverterDesign(topology, spec, m, parts, stress, "sinusoidal PWM", dev)


# ------------------------------------------------------------------------------------ loss estimate
def _losses(d, iout):
    s, p, st, dev = d.spec, d.parts, d.stress, d.device
    fsw, vin, vout = s["fsw"], s["vin"], s["vout"]
    scale = iout / s["iout"]
    pout = vout * iout
    rds, vf, rd, qg, vgs, coss, tr, tf, qrr = (dev[k] for k in ("rds", "vf", "rd", "qg", "vgs", "coss", "tr", "tf", "qrr"))
    loss = {}
    top = d.topology
    if top in ("buck", "boost", "buckboost"):
        il = st["iL_avg"] * scale
        dl = st["iL_peak"] / st["iL_avg"] - 1.0
        isw_rms = il * math.sqrt(st["duty_ideal"]) * math.sqrt(1 + (dl * 2 / 2) ** 2 / 3 * 0.25)
        idiode_avg = st["i_diode_avg"] * scale
        vds = st["v_switch"]
        ipk = il * (1 + dl)
        loss["switch conduction"] = isw_rms ** 2 * rds
        loss["diode conduction"] = idiode_avg * vf + (idiode_avg * 1.2) ** 2 * rd
        loss["switching"] = 0.5 * vds * ipk * (tr + tf) * fsw + 0.5 * coss * vds ** 2 * fsw
        loss["gate drive"] = qg * vgs * fsw
        loss["diode recovery"] = qrr * vds * fsw
        loss["inductor copper"] = (il ** 2 + (st["iL_peak"] - st["iL_avg"]) ** 2 / 3) * p["rl"]
        if p.get("rc"):
            loss["capacitor ESR"] = (st["iL_peak"] - st["iL_avg"]) ** 2 / 12 * p["rc"]
    elif top in ("sepic", "cuk"):
        i1, i2 = st["iL1_avg"] * scale, st["iL2_avg"] * scale
        ipk = (i1 + i2) * 1.1
        loss["switch conduction"] = ((i1 + i2) ** 2 * st["duty_ideal"]) * rds
        loss["diode conduction"] = i2 * vf + (i2 * 1.2) ** 2 * rd
        loss["switching"] = 0.5 * st["v_switch"] * ipk * (tr + tf) * fsw + 0.5 * coss * st["v_switch"] ** 2 * fsw
        loss["gate drive"] = qg * vgs * fsw
        loss["diode recovery"] = qrr * st["v_switch"] * fsw
        loss["inductor copper"] = (i1 ** 2 + i2 ** 2) * p["rl"]
    elif top == "flyback":
        ipk = st["i_primary_peak"] * scale
        irms = ipk * math.sqrt(st["duty_ideal"] / 3.0) * 1.2
        loss["switch conduction"] = irms ** 2 * rds
        loss["diode conduction"] = iout * vf + (iout * 1.5) ** 2 * rd
        loss["switching"] = 0.5 * st["v_switch"] * ipk * (tr + tf) * fsw + 0.5 * coss * st["v_switch"] ** 2 * fsw
        loss["gate drive"] = qg * vgs * fsw
        loss["transformer (est. 2 %)"] = 0.02 * pout
    elif top == "llc":
        ir = st["i_resonant_rms"] * scale
        loss["switch conduction"] = 2 * (ir ** 2 / 2) * rds
        loss["rectifier"] = 2 * iout * vf + (iout * 1.1) ** 2 * rd * 2
        loss["switching (ZVS: gate drive only)"] = 2 * qg * vgs * fsw
        loss["magnetics (est. 2 %)"] = 0.02 * pout
    elif top == "dab":
        ipk = st["i_inductor_peak"] * scale
        irms = ipk / math.sqrt(3) * 1.15
        loss["switch conduction (8 devices)"] = 8 * (irms ** 2 / 2) * rds
        loss["switching"] = 8 * 0.1 * 0.5 * vin * ipk * (tr + tf) * fsw
        loss["gate drive"] = 8 * qg * vgs * fsw
        loss["magnetics (est. 1.5 %)"] = 0.015 * pout
    else:                                                                   # inverters: RMS load current, two or three legs
        legs = 3 if top == "inverter3" else 2
        ia = iout * math.sqrt(2)
        loss["switch conduction"] = legs * 2 * (ia ** 2 / 4) * rds
        loss["diode conduction"] = legs * 2 * ia / math.pi * vf * 0.3
        loss["switching"] = legs * 2 * 0.5 * vin * ia / math.pi * (tr + tf) * fsw
        loss["gate drive"] = legs * 2 * qg * vgs * fsw
        loss["filter inductor"] = (3 if top == "inverter3" else 1) * iout ** 2 * 0.005 * (s["vout"] / s["iout"])
    total = sum(loss.values())
    return {"losses": loss, "total": total, "pout": pout, "efficiency": pout / (pout + total) if pout > 0 else 0.0}


# ------------------------------------------------------------------------------------ netlist generation
class _N:
    """Netlist text builder."""

    def __init__(self, title):
        self.lines = [f"* {title}", f".title {title}"]
        self.blocks = 0

    def add(self, *ln):
        self.lines.extend(ln)
        return self

    def block(self, kind, *args, **kw):
        self.blocks += 1
        self.lines.append(f"B{self.blocks} {kind} " + " ".join(str(a) for a in args) + "".join(f" {k}={v}" for k, v in kw.items()))

    def text(self):
        return "\n".join(self.lines) + "\n.end\n"


def _sw_lines(n, name, a, b, gate, d, body=False):
    dev = d.device
    n.add(f"{name} {a} {b} {gate} ron={_fmt(dev['rds'])}" + (" body_diode=1" if body else ""))


def _diode(n, name, a, k, d):
    n.add(f"{name} {a} {k} vf={_fmt(d.device['vf'])} ron={_fmt(d.device['rd'])}")


def _times(d, tstop, dt, settle=None, per=100, min_cycles=300):
    """Stop time (default: the settling time estimate plus 40 switching cycles to measure over, at least ``min_cycles``) and time step (``per`` steps per cycle)."""
    fsw = d.spec["fsw"]
    t = tstop or max((settle or 0.0) + 40.0 / fsw, min_cycles / fsw)
    return t, (dt or 1.0 / (per * fsw))


def _settle_time(d, control, loop_fc=None):
    """Rough time for the output to settle: from the crossover of a closed loop, else from the slowest pole of the averaged model."""
    if loop_fc:
        return 8.0 / loop_fc
    if d.model is not None:
        re = [abs(p.real) for p in d.model.gvd.poles() if p.real < 0]
        if re:
            return min(5.0 / min(re), 0.05)
    return 300.0 / d.spec["fsw"]


def _control_blocks(n, d, control, vo_gain=1.0, duty_ff=None, fc=None, pm=60.0):
    """Output-voltage regulation: sensor, reference, compensator, feed-forward duty and PWM.  Returns nothing; the gate signal is named ``gate``."""
    s = d.spec
    fsw = s["fsw"]
    duty = d.duty if duty_ff is None else duty_ff
    loop_fc = None
    if control == "open":
        n.block("CONST", "duty", value=_fmt(duty))
    else:
        fc = fc or fsw / 12.0
        n.blocks += 1
        n.add(f"B{n.blocks} VSENSOR vo out 0" + (f" gain={vo_gain:g}" if vo_gain != 1 else ""))
        n.block("CONST", "vref", value=_fmt(s["vout"]))
        n.block("SUM", "verr", "vref", "vo", signs="+-")
        if d.model is not None and control in ("auto", "pi", "type2", "type3"):
            if control == "auto":
                rhp = d.model.rhp_zero_hz
                fc_max = min(fc, rhp / 5.0) if rhp else fc
                comp, mg = ss.auto_compensator(d.model.gvd, fc_max, pm)
            else:
                comp = ss.design_compensator(d.model.gvd, fc, pm, control)
                mg = ss.margins(comp.tf * d.model.gvd, fc / 1e3, fc * 1e3)
            loop_fc = mg["fc"]
            d.loop_margins = mg
            if comp.kind == "pi":
                n.block("PI", "dcomp", "verr", kp=_fmt(comp.kp), ki=_fmt(comp.ki), lo=-1, hi=1)
            else:
                num = ",".join(_fmt(x) for x in comp.tf.num)
                den = ",".join(_fmt(x) for x in comp.tf.den)
                n.block("TF", "dcomp", "verr", num=num, den=den)
            d.compensator = comp
        else:                                                      # slow integral loop from the DC gain: safe for any topology
            if d.model is not None:
                gain = abs(d.model.gvd.dc_gain)
            elif d.topology == "flyback":
                gain = s["vin"] / (d.parts["n"] * (1 - duty) ** 2)            # d Vo / d D of Vo = Vin D / (n (1 - D))
            else:
                gain = s["vin"] / (1 - duty) ** 2                              # SEPIC and Cuk: Vo = Vin D / (1 - D)
            ki = 2 * math.pi * (fsw / 250.0) / gain                            # a pure integrator crossing at fsw / 250, well below the converter's resonances
            n.block("PI", "dcomp", "verr", kp=0.0, ki=_fmt(ki), lo=-1, hi=1)
            loop_fc = fsw / 250.0
        n.block("CONST", "dff", value=_fmt(duty))
        n.block("SUM", "duty_raw", "dff", "dcomp", signs="++")
        n.block("LIMITER", "duty", "duty_raw", lo=0.02, hi=0.95)
    n.block("PWM", "gate", "duty", freq=_fmt(fsw), carrier="sawtooth")
    return _settle_time(d, control, loop_fc)


def _nl_buck_boost(d, control, tstop, dt, **kw):
    s, p, top = d.spec, d.parts, d.topology
    n = _N(f"{top} converter {s['vin']:g} V -> {s['vout']:g} V ({control} loop)")
    R = s["vout"] / s["iout"]
    ind_ic = d.stress["iL_avg"]
    n.add(f"Vin in 0 DC {_fmt(s['vin'])}")
    if top == "buck":
        _sw_lines(n, "S1", "in", "sw", "gate", d)
        _diode(n, "D1", "0", "sw", d)
        n.add(f"L1 sw la {_fmt(p['L'])} ic={_fmt(ind_ic)}", f"Rl la out {_fmt(p['rl'])}")
        out_ref = "0"
    elif top == "boost":
        n.add(f"L1 in la {_fmt(p['L'])} ic={_fmt(ind_ic)}", f"Rl la sw {_fmt(p['rl'])}")
        _sw_lines(n, "S1", "sw", "0", "gate", d)
        _diode(n, "D1", "sw", "out", d)
        out_ref = "0"
    else:                                                                       # inverting buck-boost
        _sw_lines(n, "S1", "in", "sw", "gate", d)
        n.add(f"L1 sw la {_fmt(p['L'])} ic={_fmt(ind_ic)}", f"Rl la 0 {_fmt(p['rl'])}")
        _diode(n, "D1", "out", "sw", d)
        out_ref = "0"
    vc0 = s["vout"] * (-1 if top == "buckboost" else 1)
    if p["rc"] > 0:
        n.add(f"C1 out cx {_fmt(p['C'])} ic={_fmt(vc0)}", f"Rc cx {out_ref} {_fmt(p['rc'])}")
    else:
        n.add(f"C1 out {out_ref} {_fmt(p['C'])} ic={_fmt(vc0)}")
    n.add(f"Rload out {out_ref} {_fmt(R)}")
    settle = _control_blocks(n, d, control, vo_gain=-1.0 if top == "buckboost" else 1.0)
    tstop, dt = _times(d, tstop, dt, settle, per=kw.get("per", 200 if control == "open" else 250))
    n.add(f".tran {_fmt(dt)} {_fmt(tstop)}", f".window {_fmt(tstop * 0.2)}", ".plot V(out) I(L1)" + (" duty" if control != "open" else ""),
          ".measure mean V(out)", ".measure pp V(out)", ".measure mean I(L1)")
    return n.text()


def _nl_sepic_cuk(d, control, tstop, dt, **kw):
    s, p, top = d.spec, d.parts, d.topology
    n = _N(f"{top} converter {s['vin']:g} V -> {s['vout']:g} V ({control} loop)")
    R = s["vout"] / s["iout"]
    sign = 1.0 if top == "sepic" else -1.0
    n.add(f"Vin in 0 DC {_fmt(s['vin'])}", f"L1 in a1 {_fmt(p['L1'])} ic={_fmt(d.stress['iL1_avg'])}", f"Rl1 a1 a {_fmt(p['rl'])}")
    _sw_lines(n, "S1", "a", "0", "gate", d)
    if top == "sepic":
        n.add(f"Cs a b {_fmt(p['Cs'])} ic={_fmt(s['vin'])}", f"L2 b b2 {_fmt(p['L2'])} ic={_fmt(d.stress['iL2_avg'])}", f"Rl2 b2 0 {_fmt(p['rl'])}")
        _diode(n, "D1", "b", "out", d)
    else:
        n.add(f"C1 a b {_fmt(p['C1'])} ic={_fmt(s['vin'] + s['vout'])}", f"L2 b b2 {_fmt(p['L2'])} ic={_fmt(-d.stress['iL2_avg'])}", f"Rl2 b2 out {_fmt(p['rl'])}")
        n.add(f"D1 b 0 vf={_fmt(d.device['vf'])} ron={_fmt(d.device['rd'])}")
    n.add(f"C2 out 0 {_fmt(p['C'])} ic={_fmt(sign * s['vout'])}", f"Rload out 0 {_fmt(R)}")
    settle = _control_blocks(n, d, control, vo_gain=sign)
    tstop, dt = _times(d, tstop, dt, settle, per=kw.get("per", 200 if control == "open" else 250))
    n.add(f".tran {_fmt(dt)} {_fmt(tstop)}", f".window {_fmt(tstop * 0.2)}", ".plot V(out) I(L1)", ".measure mean V(out)", ".measure pp V(out)")
    return n.text()


def _nl_flyback(d, control, tstop, dt, **kw):
    s, p = d.spec, d.parts
    n = _N(f"flyback converter {s['vin']:g} V -> {s['vout']:g} V ({control} loop)")
    R = s["vout"] / s["iout"]
    n.add(f"Vin in 0 DC {_fmt(s['vin'])}", f"T1 in sw 0 sec {_fmt(p['n'])} lm={_fmt(p['Lm'])}")
    _sw_lines(n, "S1", "sw", "0", "gate", d)
    n.add(f"D1 sec out vf={_fmt(d.device['vf'])} ron={_fmt(d.device['rd'])}", f"C1 out 0 {_fmt(p['C'])} ic={_fmt(s['vout'])}", f"Rload out 0 {_fmt(R)}")
    settle = _control_blocks(n, d, control)
    tstop, dt = _times(d, tstop, dt, settle, per=kw.get("per", 200 if control == "open" else 250))
    n.add(f".tran {_fmt(dt)} {_fmt(tstop)}", f".window {_fmt(tstop * 0.2)}", ".plot V(out) V(sw)", ".measure mean V(out)", ".measure pp V(out)")
    return n.text()


def _nl_llc(d, control, tstop, dt, **kw):
    s, p = d.spec, d.parts
    fsw = kw.get("fsw", s["fsw"])
    tstop = tstop or 600 / fsw
    dt = dt or 1.0 / (200 * fsw)
    n = _N(f"LLC half-bridge {s['vin']:g} V -> {s['vout']:g} V at {fsw / 1e3:g} kHz")
    R = s["vout"] / s["iout"]
    n.add(f"Vin in 0 DC {_fmt(s['vin'])}")
    n.block("SQUARE", "sq", freq=_fmt(fsw), duty=0.5, vmin=0, vmax=1)
    n.block("DEADTIME", "gh", "gl", "sq", td=_fmt(0.02 / fsw))
    n.add(f"S1 in mid gh ron={_fmt(d.device['rds'])} body_diode=1", f"S2 mid 0 gl ron={_fmt(d.device['rds'])} body_diode=1",
          f"Lr mid ra {_fmt(p['Lr'])}", f"Cr ra p1 {_fmt(p['Cr'])}", f"T1 p1 0 s1 s2 {_fmt(p['n'])} lm={_fmt(p['Lm'])}")
    for name, a, k in (("D1", "s1", "out"), ("D2", "s2", "out"), ("D3", "0", "s1"), ("D4", "0", "s2")):
        n.add(f"{name} {a} {k} vf={_fmt(d.device['vf'])} ron={_fmt(d.device['rd'])}")
    n.add(f"Co out 0 {_fmt(p['C'])} ic={_fmt(s['vout'])}", f"Rload out 0 {_fmt(R)}")
    n.add(f".tran {_fmt(dt)} {_fmt(tstop)}", f".window {_fmt(tstop * 0.3)}", ".plot V(out) I(Lr)", ".measure mean V(out)", ".measure pp V(out)")
    return n.text()


def _nl_dab(d, control, tstop, dt, **kw):
    s, p = d.spec, d.parts
    fsw = s["fsw"]
    phi = kw.get("phase", d.duty)                                   # cycles
    tstop = tstop or 800 / fsw
    dt = dt or 1.0 / (200 * fsw)
    n = _N(f"dual active bridge {s['vin']:g} V -> {s['vout']:g} V, phase shift {360 * phi:.1f} degrees")
    R = s["vout"] / s["iout"]
    n.add(f"Vin in 0 DC {_fmt(s['vin'])}")
    n.block("SQUARE", "qa", freq=_fmt(fsw), duty=0.5)
    n.block("DEADTIME", "a1", "a2", "qa", td=_fmt(0.01 / fsw))
    n.block("SQUARE", "qb", freq=_fmt(fsw), duty=0.5, delay=_fmt(0.5 / fsw))
    n.block("DEADTIME", "b1", "b2", "qb", td=_fmt(0.01 / fsw))
    n.block("SQUARE", "qc", freq=_fmt(fsw), duty=0.5, delay=_fmt(phi / fsw))
    n.block("DEADTIME", "c1", "c2", "qc", td=_fmt(0.01 / fsw))
    n.block("SQUARE", "qd", freq=_fmt(fsw), duty=0.5, delay=_fmt(phi / fsw + 0.5 / fsw))
    n.block("DEADTIME", "d1", "d2", "qd", td=_fmt(0.01 / fsw))
    r = _fmt(d.device["rds"])
    n.add(f"S1 in ma a1 ron={r} body_diode=1", f"S2 ma 0 a2 ron={r} body_diode=1", f"S3 in mb b1 ron={r} body_diode=1", f"S4 mb 0 b2 ron={r} body_diode=1",
          f"L1 ma pa {_fmt(p['L'])}", f"T1 pa mb s1 s2 {_fmt(p['n'])}",
          f"S5 out mc c1 ron={r} body_diode=1", f"S6 mc 0 c2 ron={r} body_diode=1", f"S7 out md d1 ron={r} body_diode=1", f"S8 md 0 d2 ron={r} body_diode=1",
          "Rs1 s1 mc 1u", "Rs2 s2 md 1u", f"Co out 0 {_fmt(p['C'])} ic={_fmt(s['vout'])}", f"Rload out 0 {_fmt(R)}")
    n.add(f".tran {_fmt(dt)} {_fmt(tstop)}", f".window {_fmt(tstop * 0.3)}", ".plot V(out) I(L1)", ".measure mean V(out)", ".measure mean I(Rload)")
    return n.text()


def _nl_inverter(d, control, tstop, dt, **kw):
    s, p = d.spec, d.parts
    f0 = s.get("f0", 50.0)
    fsw = s["fsw"]
    tstop = tstop or 4.0 / f0
    dt = dt or 1.0 / (100 * fsw)
    m = d.duty
    n = _N(f"single-phase full-bridge inverter, {s['vin']:g} V DC -> {s['vout']:g} V rms at {f0:g} Hz")
    r = _fmt(d.device["rds"])
    n.add(f"Vdc dc 0 DC {_fmt(s['vin'])}")
    n.block("SINE", "ref", amp=_fmt(m), freq=_fmt(f0))
    n.block("GAIN", "refn", "ref", k=-1)
    n.block("TRIANGLE", "car", freq=_fmt(fsw), vmin=-1, vmax=1)
    n.block("COMPARATOR", "ca", "ref", "car")
    n.block("COMPARATOR", "cb", "refn", "car")
    n.block("DEADTIME", "a1", "a2", "ca", td=_fmt(0.01 / fsw))
    n.block("DEADTIME", "b1", "b2", "cb", td=_fmt(0.01 / fsw))
    n.add(f"S1 dc ma a1 ron={r} body_diode=1", f"S2 ma 0 a2 ron={r} body_diode=1", f"S3 dc mb b1 ron={r} body_diode=1", f"S4 mb 0 b2 ron={r} body_diode=1",
          f"Lf1 ma fa {_fmt(p['Lf'])}", f"Lf2 mb fb {_fmt(p['Lf'])}", f"Cf fa fb {_fmt(p['Cf'])}", f"Rload fa fb {_fmt(p['R_load'])}", "Rref fb 0 1meg")
    n.add(f".tran {_fmt(dt)} {_fmt(tstop)}", f".window {_fmt(2.0 / f0)}", ".plot V(fa,fb)", ".measure rms V(fa,fb)", ".measure thd V(fa,fb) " + _fmt(f0))
    return n.text()


def _nl_inverter3(d, control, tstop, dt, **kw):
    s, p = d.spec, d.parts
    f0 = s.get("f0", 50.0)
    fsw = s["fsw"]
    tstop = tstop or 4.0 / f0
    dt = dt or 1.0 / (100 * fsw)
    m = d.duty
    n = _N(f"three-phase inverter, {s['vin']:g} V DC -> {s['vout']:g} V rms phase at {f0:g} Hz")
    r = _fmt(d.device["rds"])
    n.add(f"Vdc dc 0 DC {_fmt(s['vin'])}", "Rmid dc mid 1meg", "Rmid2 mid 0 1meg")
    n.block("TRIANGLE", "car", freq=_fmt(fsw), vmin=-1, vmax=1)
    for k, ph in enumerate((0, -120, 120)):
        ch = "abc"[k]
        n.block("SINE", f"r{ch}", amp=_fmt(m), freq=_fmt(f0), phase=ph)
        n.block("COMPARATOR", f"c{ch}", f"r{ch}", "car")
        n.block("DEADTIME", f"{ch}h", f"{ch}l", f"c{ch}", td=_fmt(0.01 / fsw))
        n.add(f"S{ch}h dc m{ch} {ch}h ron={r} body_diode=1", f"S{ch}l m{ch} 0 {ch}l ron={r} body_diode=1",
              f"Lf{ch} m{ch} f{ch} {_fmt(p['Lf'])}", f"Cf{ch} f{ch} n {_fmt(p['Cf'])}", f"Rl{ch} f{ch} n {_fmt(p['R_load'])}")
    n.add("Rn n 0 1meg")
    n.add(f".tran {_fmt(dt)} {_fmt(tstop)}", f".window {_fmt(2.0 / f0)}", ".plot V(fa,n) V(fb,n) V(fc,n)", ".measure rms V(fa,n)", ".measure thd V(fa,n) " + _fmt(f0))
    return n.text()


_NETLISTS = {"buck": _nl_buck_boost, "boost": _nl_buck_boost, "buckboost": _nl_buck_boost, "sepic": _nl_sepic_cuk, "cuk": _nl_sepic_cuk,
             "flyback": _nl_flyback, "llc": _nl_llc, "dab": _nl_dab, "inverter": _nl_inverter, "inverter3": _nl_inverter3}


# ------------------------------------------------------------------------------------ LLC helper
def _gain_curve(self, fns=None, q=None, ln=None):
    st = self.stress
    fns = np.linspace(0.5, 2.0, 61) if fns is None else np.asarray(fns, float)
    return fns, llc_gain(fns, ln or st["Ln"], q or st["Q"])


ConverterDesign.gain_curve = _gain_curve  # type: ignore[attr-defined]
