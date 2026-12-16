"""Magnetics design for power converters: gapped-ferrite inductors, flyback and forward / bridge transformers.

    d = design_inductor(L=47e-6, ipk=6.0, irms=5.2, di_pp=1.5, fsw=100e3)        # core, turns, gap, wire, losses, temperature rise
    print(d.to_text())
    d.spice_line("L1", "sw", "out")        # 'L1 sw out 4.7e-05 isat=...': the saturating inductor model of the netlist
    t = design_flyback_transformer(lm=60e-6, ipk=3.5, irms=1.8, n=4.0, fsw=100e3, iout=2.0)
    x = design_transformer(vp=400, p=500, fsw=100e3, n=8.0)

The method is the standard area-product design: pick the smallest catalogue core whose window and cross-section hold the turns that keep the peak flux
density below ``bmax`` at the peak current, set the gap for the inductance, choose the wire for the current density (litz-like strands when a single
wire is thicker than two skin depths), then estimate copper loss (DC resistance times a Dowell AC factor), core loss (Steinmetz equation on the AC flux
swing) and the temperature rise.  The catalogue is a small table of **generic** ferrite E / ETD / PQ core dimensions, close to but not exactly any vendor's
data: check the final design against the datasheet of the part you buy.  Fringing flux at the gap is approximated by a correction factor.
"""
import math
from dataclasses import dataclass, field

MU0 = 4e-7 * math.pi
RHO_CU = 1.72e-8 * (1 + 0.00393 * (100 - 20))                          # copper at 100 degC, ohm m

# name: (Ae mm2, le mm, Aw window mm2, MLT mm per turn, bw winding width mm)   generic ferrite (3C90 class) cores
CORES = {
    "EE16": (20.1, 35.0, 24.0, 34.0, 6.0), "EE19": (23.0, 39.4, 32.0, 38.0, 7.0), "EE25": (40.0, 48.7, 55.0, 48.0, 9.0),
    "EE30": (60.0, 58.0, 84.0, 58.0, 12.0), "ETD29": (76.0, 72.0, 90.0, 52.0, 14.0), "ETD34": (97.1, 78.6, 123.0, 60.0, 17.0),
    "ETD39": (125.0, 92.2, 177.0, 69.0, 20.0), "ETD44": (173.0, 103.0, 213.0, 77.0, 23.0), "ETD49": (211.0, 114.0, 273.0, 85.0, 26.0),
    "ETD54": (280.0, 127.0, 316.0, 96.0, 29.0), "ETD59": (368.0, 139.0, 366.0, 102.0, 31.0), "PQ26/25": (118.0, 55.5, 88.0, 55.0, 8.0),
    "PQ32/30": (161.0, 74.7, 114.0, 61.0, 10.0), "PQ40/40": (201.0, 102.0, 220.0, 75.0, 16.0), "E65": (532.0, 147.0, 540.0, 130.0, 44.0),
}
# Steinmetz for a 3C90-class ferrite: loss density 80 kW/m3 at 100 kHz, 100 mT peak, 100 degC (exponents for 25 - 200 kHz)
STEINMETZ = {"f_ref": 100e3, "b_ref": 0.1, "pv_ref": 80e3, "alpha": 1.5, "beta": 2.6}
BSAT = 0.39                                                              # saturation flux density of the ferrite at 100 degC (T)

AWG = {n: 0.127e-3 * 92 ** ((36 - n) / 39.0) for n in range(10, 41)}    # bare copper diameter (m)


def awg_for_area(area_m2):
    """Thinnest standard wire whose copper cross-section reaches ``area_m2``: (AWG number, bare diameter in m); the thickest wire in the table when none does."""
    for n in sorted(AWG, reverse=True):                                 # thin to thick
        if math.pi * AWG[n] ** 2 / 4 >= area_m2 * 0.999:
            return n, AWG[n]
    n = min(AWG)
    return n, AWG[n]


def skin_depth(f, temp=100.0):
    rho = 1.72e-8 * (1 + 0.00393 * (temp - 20.0))
    return math.sqrt(rho / (math.pi * f * MU0))


def dowell_factor(d, delta, layers, fill=0.8):
    """AC / DC resistance ratio of a winding of round wire (Dowell, equivalent foil), ``layers`` layers deep."""
    if d <= 0 or delta <= 0:
        return 1.0
    a = (math.pi / 4.0) ** 0.75 * math.sqrt(fill) * d / delta
    if a < 1e-6:
        return 1.0
    m = max(layers, 1)
    s1 = (math.sinh(2 * a) + math.sin(2 * a)) / (math.cosh(2 * a) - math.cos(2 * a))
    s2 = (math.sinh(a) - math.sin(a)) / (math.cosh(a) + math.cos(a))
    return max(1.0, a * (s1 + 2.0 * (m * m - 1) / 3.0 * s2))


def core_loss_density(f, b_pk, steinmetz=None):
    """Steinmetz loss density (W/m3) at frequency f and peak AC flux density b_pk."""
    s = steinmetz or STEINMETZ
    return s["pv_ref"] * (f / s["f_ref"]) ** s["alpha"] * (b_pk / s["b_ref"]) ** s["beta"]


def temperature_rise(p_loss, ve_mm3):
    """Surface temperature rise (K) from the total loss, with McLyman's empirical relation on the core's surface area (approximated from its volume)."""
    area_cm2 = 6.8 * (ve_mm3 / 1000.0) ** (2.0 / 3.0) * 1.4              # core plus winding surface
    return 450.0 * (p_loss / area_cm2) ** 0.826


@dataclass
class MagneticDesign:
    kind: str
    core: str
    turns: int
    gap_mm: float
    wire: str
    strands: int
    spec: dict
    b_peak: float
    b_ac: float
    r_dc: float
    r_ac_factor: float
    p_cu: float
    p_core: float
    d_t: float
    window_fill: float
    ae_mm2: float
    ve_mm3: float
    secondary: dict = field(default_factory=dict)
    notes: list = field(default_factory=list)

    @property
    def p_total(self):
        return self.p_cu + self.p_core

    @property
    def l_h(self):
        return self.spec["L"]

    @property
    def isat(self):
        """Current at which the flux density reaches saturation (A); infinity for a transformer (no gap, no stored energy)."""
        return BSAT * self.turns * self.ae_mm2 * 1e-6 / self.spec["L"] if self.spec["L"] else math.inf

    def al_nh(self):
        return self.spec["L"] / self.turns ** 2 * 1e9

    def to_text(self):
        s = self.spec
        out = [f"{self.kind}: {self.core}, {self.turns} turns of {self.wire}" + (f" x {self.strands} strands" if self.strands > 1 else "") +
               f", air gap {self.gap_mm:.2f} mm (L = {s['L'] * 1e6:.1f} uH, AL = {self.al_nh():.0f} nH/N2)",
               f"peak flux density {self.b_peak * 1e3:.0f} mT at {s['ipk']:.2f} A (saturates at {self.isat:.1f} A), AC swing {self.b_ac * 1e3:.0f} mT peak",
               f"copper {self.r_dc * 1e3:.1f} mohm dc x {self.r_ac_factor:.2f} = {self.p_cu:.2f} W, core {self.p_core:.2f} W, total {self.p_total:.2f} W, "
               f"temperature rise about {self.d_t:.0f} K, window fill {100 * self.window_fill:.0f} %"]
        if self.secondary:
            out.append("secondary: " + ", ".join(f"{k} {v}" for k, v in self.secondary.items()))
        out += [f"note: {n}" for n in self.notes]
        return "\n".join(out)

    def spice_line(self, name, a, b):
        """A netlist line for the saturating inductor model of this design."""
        return f"{name} {a} {b} {self.spec['L']:.6g} isat={self.isat:.4g}"


def _wire_for(irms, fsw, j_max, area_cu_target=None):
    """Wire (awg, strands, bare diameter, copper area) for a current: one conductor up to two skin depths thick, otherwise litz-like strands of about one skin depth in parallel."""
    area = irms / j_max
    delta = skin_depth(fsw)
    awg_j, d_j = awg_for_area(area)
    d = d_j
    strands = 1
    if d_j > 2 * delta:                                                 # litz-like: strands about one skin depth thick, twisted in parallel
        d = delta
        awg_s, d = awg_for_area(math.pi * d ** 2 / 4)
        a1 = math.pi * d ** 2 / 4
        strands = max(1, math.ceil(area / a1))
        return awg_s, strands, d, strands * a1
    return awg_j, strands, d, math.pi * d ** 2 / 4


def design_inductor(L, ipk, irms, fsw, di_pp=None, bmax=0.28, ku=0.3, j_max=4e6, cores=None):
    """Gapped-ferrite inductor of inductance ``L`` (H) carrying peak current ``ipk`` and RMS current ``irms`` (A); ``di_pp`` is the peak-to-peak ripple current
    at ``fsw`` that drives the core loss (default 30 % of the peak).  ``bmax`` the design peak flux density (T, below saturation with margin), ``ku`` the
    window utilisation, ``j_max`` the current density (A/m2)."""
    di_pp = 0.3 * ipk if di_pp is None else di_pp
    awg, strands, d, a_cu = _wire_for(irms, fsw, j_max)
    delta = skin_depth(fsw)
    for name in (cores or sorted(CORES, key=lambda k: CORES[k][0] * CORES[k][1])):
        ae, le, aw, mlt, bw = CORES[name]
        ae_m, le_m, aw_m, mlt_m, bw_m = ae * 1e-6, le * 1e-3, aw * 1e-6, mlt * 1e-3, bw * 1e-3
        n = max(1, math.ceil(L * ipk / (bmax * ae_m)))
        d_ins = d * 1.12 + 0.05e-3
        if n * a_cu > ku * aw_m:                                        # the copper does not fit the window
            continue
        # gap from the inductance: L = mu0 N^2 Ae / lg (with fringing, lg shrinks by the factor sqrt-law ~ 1 + lg/sqrt(Ae) ln(2 bw / lg))
        lg = MU0 * n * n * ae_m / L - le_m / 2000.0                       # subtract the core's own reluctance (mu_r ~ 2000)
        if lg <= 0:
            continue
        for _ in range(8):                                                # fringing makes the effective area larger: iterate the gap
            fr = 1.0 + lg / math.sqrt(ae_m) * math.log(2.0 * bw_m / lg) if lg < bw_m else 1.0
            lg = MU0 * n * n * ae_m * fr / L - le_m / 2000.0
        if lg <= 0 or lg > 0.4 * math.sqrt(ae_m) * 3:
            continue
        b_pk = L * ipk / (n * ae_m)
        if b_pk > BSAT * 0.9:
            continue
        tp_layer = max(int(bw_m / (d_ins * (1 if strands == 1 else math.sqrt(strands)))), 1)
        layers = max(1, math.ceil(n / tp_layer))
        r_dc = RHO_CU * n * mlt_m / a_cu
        fr_ac = dowell_factor(d, delta, layers)
        p_cu = irms ** 2 * r_dc * fr_ac
        b_ac = L * di_pp / (2.0 * n * ae_m)
        ve = ae * le
        p_core = core_loss_density(fsw, b_ac) * ve * 1e-9
        notes = []
        if b_ac > 0.2:
            notes.append("the AC flux swing is large: core loss will dominate; consider a larger core or a higher frequency")
        if fr_ac > 2.5:
            notes.append(f"the AC resistance is {fr_ac:.1f} times the DC value: use litz or thinner interleaved strands")
        return MagneticDesign("inductor", name, n, lg * 1e3, f"AWG{awg}", strands, {"L": L, "ipk": ipk, "irms": irms, "fsw": fsw, "di_pp": di_pp},
                              b_pk, b_ac, r_dc, fr_ac, p_cu, p_core, temperature_rise(p_cu + p_core, ve), n * a_cu / aw_m, ae, ve, notes=notes)
    raise ValueError("no catalogue core is large enough: raise the frequency, the flux density or the current density, or split the inductor")


def design_flyback_transformer(lm, ipk, irms, n, fsw, iout, vout=None, bmax=0.28, ku=0.3, j_max=4e6, di_pp=None):
    """Gapped flyback transformer: primary magnetising inductance ``lm`` with peak primary current ``ipk`` (A), turns ratio ``n`` = Np / Ns and the secondary
    RMS current estimated from the output current.  The core carries the energy in its gap; the secondary turns follow from the ratio."""
    d = design_inductor(lm, ipk, irms, fsw, di_pp, bmax, ku, j_max)
    ns = max(1, round(d.turns / n))
    i_sec_rms = iout * 1.5                                              # secondary current is triangular over about half the period
    awg, strands, dd, a_cu = _wire_for(i_sec_rms, fsw, j_max)
    d.kind = "flyback transformer"
    d.secondary = {"turns": ns, "ratio": f"{d.turns}:{ns}", "wire": f"AWG{awg}" + (f" x {strands}" if strands > 1 else ""), "rms current": f"{i_sec_rms:.2f} A"}
    d.notes.append("the secondary winding adds to the window fill and the copper loss; check the total against the window area, and interleave the windings to keep leakage low")
    return d


def design_transformer(vp, p, fsw, n=1.0, dmax=0.45, bmax=0.12, ku=0.25, j_max=4e6, topology="forward"):
    """Forward / bridge transformer (no gap): turns from the volt-seconds (``vp`` is the primary voltage while it is applied, ``dmax`` the largest conducting fraction
    of the period; bridges apply the voltage in both directions) with a flux density ``bmax`` for low core loss; primary RMS current from the power ``p``.
    Returns a MagneticDesign with the secondary turns for the ratio ``n`` = Np / Ns."""
    swing = 2.0 if topology in ("fullbridge", "halfbridge", "pushpull", "bridge") else 1.0           # bridges swing the flux both ways
    i_rms = p / (vp * 0.9) * math.sqrt(dmax / 0.5 if swing == 1.0 else 1.0)
    awg, strands, d, a_cu = _wire_for(i_rms, fsw, j_max)
    delta = skin_depth(fsw)
    for name in sorted(CORES, key=lambda k: CORES[k][0] * CORES[k][1]):
        ae, le, aw, mlt, bw = CORES[name]
        ae_m, aw_m, mlt_m = ae * 1e-6, aw * 1e-6, mlt * 1e-3
        if swing == 2.0:                                                   # +/- vp applied for half a period each: delta B = vp / (2 fsw N Ae) 
            np_ = max(1, math.ceil(vp * 0.5 / (fsw * 2.0 * bmax * ae_m)))
        else:                                                              # unipolar: delta B = vp dmax / (fsw N Ae), swing from 0 to Bpk
            np_ = max(1, math.ceil(vp * dmax / (fsw * bmax * ae_m)))
        ns_ = max(1, round(np_ / n))
        fill = (np_ * a_cu + ns_ * a_cu * n) / aw_m
        if fill > ku:
            continue
        b_pk = vp * 0.5 / (fsw * np_ * ae_m) / 2.0 if swing == 2.0 else vp * dmax / (fsw * np_ * ae_m)
        layers = max(1, math.ceil(np_ * d * 1.2 / (bw * 1e-3)))
        r_dc = RHO_CU * np_ * mlt_m / a_cu
        fr_ac = dowell_factor(d, delta, layers)
        p_cu = i_rms ** 2 * r_dc * fr_ac * 2.0                            # primary and (similar) secondary
        ve = ae * le
        p_core = core_loss_density(fsw, b_pk) * ve * 1e-9
        td = MagneticDesign("transformer", name, np_, 0.0, f"AWG{awg}", strands, {"L": 0.0, "ipk": i_rms * 1.2, "irms": i_rms, "fsw": fsw, "di_pp": 0.0},
                            b_pk, b_pk, r_dc, fr_ac, p_cu, p_core, temperature_rise(p_cu + p_core, ve), fill, ae, ve)
        td.secondary = {"turns": ns_, "ratio": f"{np_}:{ns_}", "wire": f"AWG{awg}" + (f" x {strands}" if strands > 1 else "")}
        return td
    raise ValueError("no catalogue core holds this transformer: raise the frequency or split the power")
