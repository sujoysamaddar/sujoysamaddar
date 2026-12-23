"""Optoelectronic circuit elements: LED and laser diode, photodiode / solar cell, optocoupler.

    LED("D1", "a", "k", color="red", if_ref=20e-3)                 # netlist: O1 a k color=red
    Photodiode("Z1", "a", "k", light=1e-3, wl=850)                 # netlist: Z1 a k light=1m wl=850
    Optocoupler("A1", "a", "k", "c", "e", ctr=1.0, if_ref=5e-3)    # netlist: A1 a k c e ctr=1.0 if=5m

LED          A Shockley diode set up from the forward voltage at a reference current (colour table or ``vf=``), plus the light it gives: the
             radiant power is the external quantum efficiency times the photon energy per electron (efficiency droop with current, falling with
             junction temperature), the luminous flux follows from the eye's photopic response (or a lumens-per-watt figure for phosphor
             white), and the junction temperature follows the dissipated power through a thermal resistance and capacitance, which lowers the forward
             voltage by about 2 mV/K.  With a threshold current ``ith`` the part is a laser diode: light only above threshold, with a slope efficiency
             in W/A.  Probes: I, Vd, popt (W), lumen (lm), tj (degC), eff (wall-plug efficiency).
Photodiode   A Shockley diode with a photocurrent source in parallel: Iph = responsivity x optical power x gain.  The light is a number (W), a
             control signal (so a lamp, an LED's ``popt`` probe or a lookup table can drive it) or a function of time.  Unbiased into a load it is a
             solar cell; reverse biased it is a fast detector; the dark current, capacitance and shunt resistance are parameters.
             Probes: I (positive forward, negative while generating), Vd, iph (A), light (W).
Optocoupler  An LED and a phototransistor with no electrical connection between them: the output current is the current transfer ratio times
             the LED current (with its roll-off at high current) shaped by the collector voltage (saturation below ``vsat``, Early slope above),
             with an optional bandwidth.  Probes: I (LED current), Ic, Vce, Vf, ctr.
"""
import math

from ..core.devices import GMIN, PNDiode, _exp, _lin_current, pnjlim, thermal_voltage
from ..core.elements import Element, Resistor, _v, stamp_g, stamp_i
from ..core.changes import register_default_attr

H_C = 1239.84198                   # h c / q in V nm: photon energy in eV = H_C / wavelength(nm)
LM_PER_W = 683.0                   # luminous efficacy of 555 nm light


def eye_v(wl_nm):
    """CIE photopic luminosity function V(lambda) (Gaussian approximation, peak 1 at 555 nm)."""
    x = wl_nm / 1000.0
    return max(0.0, 1.019 * math.exp(-285.4 * (x - 0.559) ** 2))


# colour: (peak wavelength nm, Vf at 20 mA, ideality n, external quantum efficiency at low current, droop current A, lm per optical watt or None)
COLORS = {
    "uv": (395.0, 3.40, 3.0, 0.30, 0.15, None),
    "blue": (455.0, 3.05, 2.8, 0.50, 0.20, None),
    "green": (525.0, 3.15, 2.8, 0.20, 0.15, None),
    "amber": (592.0, 2.10, 2.0, 0.20, 0.30, None),
    "red": (630.0, 1.95, 2.0, 0.35, 0.30, None),
    "ir850": (850.0, 1.45, 1.8, 0.30, 0.60, None),
    "ir940": (940.0, 1.30, 1.8, 0.25, 0.60, None),
    "white": (455.0, 3.05, 2.8, 0.40, 0.20, 300.0),
    "laser": (650.0, 2.20, 2.0, 0.0, 1.0, None),
}


class LED(PNDiode):
    """LED or laser diode (see the module docstring).  nodes: anode a, cathode k."""

    def __init__(self, name, a, k, color="red", wl=None, vf=None, if_ref=0.02, n=None, rs=None, eqe=None, i_droop=None, lm_per_w=None,
                 cj=0.0, rth=0.0, cth=0.0, ta=25.0, tc_vf=-0.002, tc_eqe=-0.001, ith=None, eta_s=None):
        color = str(color).lower()
        if color not in COLORS:
            raise ValueError(f"{name}: unknown colour {color!r}; choose from {', '.join(COLORS)}")
        wl0, vf0, n0, eqe0, idr0, lmw0 = COLORS[color]
        self.color = color
        self.wl = float(wl or wl0)
        self.vf_ref = float(vf if vf is not None else vf0 if wl is None else max(H_C / self.wl + 0.15, 0.8))
        self.if_ref = float(if_ref)
        nn = float(n if n is not None else n0)
        vt = thermal_voltage(25.0)
        is_ = self.if_ref / (math.exp(self.vf_ref / (nn * vt)) - 1.0)
        rs = float(rs) if rs is not None else (3.0 if color == "laser" else 0.5)
        super().__init__(name, a, k, is_=is_, n=nn, rs=rs, cj=cj, temp=25.0)
        self.eqe0 = float(eqe if eqe is not None else eqe0)
        self.i_droop = float(i_droop if i_droop is not None else idr0 * max(self.if_ref / 0.02, 1.0))      # the table is for 20 mA parts: a 350 mA part droops later
        self.ith = float(ith) if ith is not None else (0.02 if color == "laser" else 0.0)
        self.eta_s = float(eta_s) if eta_s is not None else 0.6
        self.lm_per_w = float(lm_per_w) if lm_per_w is not None else (lmw0 if lmw0 is not None else LM_PER_W * eye_v(self.wl))
        self.rth, self.cth, self.ta = float(rth), float(cth), float(ta)
        self.tc_vf, self.tc_eqe = float(tc_vf), float(tc_eqe)
        self.is_25 = is_
        self.vt25 = vt

    # -- optics
    def optical_power(self, i, tj):
        """Radiant power (W) at forward current i and junction temperature tj."""
        if i <= 0:
            return 0.0
        k = max(1.0 + self.tc_eqe * (tj - 25.0), 0.0)
        if self.ith > 0:
            return self.eta_s * max(i - self.ith, 0.0) * k
        return self.eqe0 / (1.0 + i / self.i_droop) * i * (H_C / self.wl) * k

    def init(self, ctx):
        super().init(ctx)
        self.tj = self.ta
        self._popt = self._pel = 0.0
        self._set_temperature()

    def _set_temperature(self):
        self.is_ = self.is_25 * math.exp(-self.tc_vf * (self.tj - 25.0) / (self.n * self.vt25))
        self.vcrit = self.vt * math.log(self.vt / (math.sqrt(2) * self.is_))

    def update(self, x, ctx):
        super().update(x, ctx)
        i = self._i
        self._pel = max(i * (self._vd + i * self.rs), 0.0)
        self._popt = self.optical_power(i, self.tj)
        if self.rth > 0:                                   # junction temperature follows the heat the LED sheds
            heat = max(self._pel - self._popt, 0.0)
            tss = self.ta + self.rth * heat
            if self.cth > 0:
                self.tj += (tss - self.tj) * (1.0 - math.exp(-ctx.dt / (self.rth * self.cth)))
            else:
                self.tj = tss
            self._set_temperature()

    def probes(self, x):
        n = self.name
        return {f"I({n})": self._i, f"Vd({n})": self._vd, f"popt({n})": self._popt, f"lumen({n})": self.lm_per_w * self._popt,
                f"tj({n})": self.tj, f"eff({n})": (self._popt / self._pel if self._pel > 1e-12 else 0.0)}


class Photodiode(PNDiode):
    """Photodiode / solar cell.  nodes: anode a, cathode k.  ``light`` is the optical power on the detector in watts (a number, a
    control-signal name or a function of time); ``resp`` the responsivity in A/W (default qe x wavelength / 1240); ``m`` an avalanche gain;
    ``idark`` the dark current at the operating bias; ``rsh`` a shunt resistance; ``cj`` the junction capacitance."""

    def __init__(self, name, a, k, light=0.0, resp=None, wl=850.0, qe=0.8, m=1.0, is_=2e-12, n=1.1, rs=10.0, rsh=None, cj=0.0, idark=0.0):
        super().__init__(name, a, k, is_=is_, n=n, rs=rs, cj=cj)
        self.wl, self.qe, self.m = float(wl), float(qe), float(m)
        self.resp = float(resp) if resp is not None else self.qe * self.wl / H_C
        self.rsh = None if rsh in (None, 0) else float(rsh)
        self.idark = float(idark)
        self.light_spec = light
        self.p_light = self.iph = 0.0

    def expand(self):
        out = super().expand()
        if self.rsh:
            out.append(Resistor(f"{self.name}_rsh", self.nodes[0], self.nodes[1], self.rsh))
        return out

    def _val(self, spec, ctx):
        if isinstance(spec, str):
            return float(ctx.signals.get(spec, 0.0))
        if callable(spec):
            return float(spec(ctx.t))
        return float(spec)

    def init(self, ctx):
        super().init(ctx)
        self.p_light = max(self._val(self.light_spec, ctx), 0.0)
        self.iph = self.m * self.resp * self.p_light

    def stamp_b(self, rhs, ctx):
        self.p_light = max(self._val(self.light_spec, ctx), 0.0)
        self.iph = self.m * self.resp * self.p_light

    def iv(self, vd):
        i, g = super().iv(vd)
        return i - self.iph - (self.idark if vd < 0 else 0.0), g

    def probes(self, x):
        n = self.name
        return {f"I({n})": self._i, f"Vd({n})": self._vd, f"iph({n})": self.iph, f"light({n})": self.p_light}


class Optocoupler(Element):
    """LED (a, k) driving a phototransistor (c, e) across an isolation barrier (see the module docstring).

    ctr      current transfer ratio at ``if_ref`` (output / input current, 1.0 = 100 %), falling off at low and high LED current around ``i_peak``
    vf       LED forward voltage at ``if_ref``
    vsat     collector-emitter voltage below which the output transistor saturates
    va       Early voltage (output conductance)
    iceo     dark current of the output transistor
    bw       output bandwidth in Hz (0 or None: instantaneous)
    """
    is_nonlinear = True

    def __init__(self, name, a, k, c, e, ctr=1.0, if_ref=5e-3, vf=1.2, n=1.8, vsat=0.3, va=100.0, iceo=1e-8, bw=None, i_peak=8e-3, rolloff=0.12):
        super().__init__(name, a, k, c, e)
        self.ctr, self.if_ref, self.vf_ref, self.n = float(ctr), float(if_ref), float(vf), float(n)
        self.vt = self.n * thermal_voltage(25.0)
        self.is_ = self.if_ref / (math.exp(self.vf_ref / self.vt) - 1.0)
        self.vcrit = self.vt * math.log(self.vt / (math.sqrt(2) * self.is_))
        self.vsat, self.va, self.iceo = float(vsat), float(va), float(iceo)
        self.bw = float(bw) if bw else 0.0
        self.i_peak, self.rolloff = float(i_peak), float(rolloff)
        # normalise the roll-off so that the transfer ratio is exactly ctr at if_ref
        self._g_ref = math.exp(-self.rolloff * math.log(self.if_ref / self.i_peak) ** 2)

    # transfer characteristic: Ic0(If) and its slope
    def _ic0(self, i_f):
        if i_f <= 1e-15:
            return 0.0, 0.0
        L = math.log(i_f / self.i_peak)
        g = math.exp(-self.rolloff * L * L) / self._g_ref
        ic0 = self.ctr * i_f * g
        return ic0, ic0 / i_f * (1.0 - 2.0 * self.rolloff * L)

    def _out(self, vce):
        """Collector shape factor f(vce) and its derivative: saturation below vsat (an algebraic knee, which Newton handles
        better than tanh), Early slope above."""
        vk = self.vsat / 4.0
        r = math.sqrt(vce * vce + vk * vk)
        t = vce / r
        early = 1.0 + max(vce, 0.0) / self.va
        f = t * early
        df = (vk * vk / (r ** 3)) * early + (t / self.va if vce > 0 else 0.0)
        return f, df

    def init(self, ctx):
        self.vd_it = self.vce_it = 0.0
        self.limited = False
        self.y = 0.0                                          # filtered transfer current (only with a bandwidth)
        self._op = dict(i_f=0.0, ic=0.0, vce=0.0, vf=0.0, ctr=0.0)

    def stamp_nl(self, A, rhs, x, ctx):
        a, k, c, e = self.idx
        vd_raw = _v(x, a) - _v(x, k)
        vd, l1 = pnjlim(vd_raw, self.vd_it, self.vt, self.vcrit)
        self.vd_it = vd
        ex = _exp(vd / self.vt)
        i_f = self.is_ * (ex - 1.0) + GMIN * vd
        gd = self.is_ / self.vt * ex + GMIN
        stamp_g(A, a, k, gd)
        stamp_i(rhs, a, k, i_f - gd * vd)
        vce_raw = _v(x, c) - _v(x, e)
        lim = self.vsat / 2.0 + 0.5 * abs(self.vce_it)           # keep Newton from jumping across the saturation knee
        vce = self.vce_it + max(-lim, min(lim, vce_raw - self.vce_it))
        self.limited = l1 or abs(vce - vce_raw) > 1e-12      # tell the solver this iteration was limited, so it keeps iterating
        self.vce_it = vce
        f, df = self._out(vce)
        if self.bw:
            ic = self.y * f + self.iceo * f
            gm = 0.0
        else:
            ic0, d_ic0 = self._ic0(i_f)
            ic = (ic0 + self.iceo) * f
            gm = d_ic0 * gd * f
        go = (ic / f * df) if f else 0.0
        const = ic - gm * vd - go * vce
        _lin_current(A, rhs, c, const, [(a, gm), (k, -gm), (c, go), (e, -go)])
        _lin_current(A, rhs, e, -const, [(a, -gm), (k, gm), (c, -go), (e, go)])

    def update(self, x, ctx):
        a, k, c, e = self.idx
        vd = _v(x, a) - _v(x, k)
        self.vd_it = vd
        i_f = self.is_ * (_exp(vd / self.vt) - 1.0)
        vce = _v(x, c) - _v(x, e)
        self.vce_it = vce
        f, _ = self._out(vce)
        ic0, _ = self._ic0(i_f)
        if self.bw:
            self.y += (ic0 - self.y) * (1.0 - math.exp(-ctx.dt * 2.0 * math.pi * self.bw))
            ic = (self.y + self.iceo) * f
        else:
            ic = (ic0 + self.iceo) * f
        self._op = dict(i_f=i_f, ic=ic, vce=vce, vf=vd, ctr=(ic0 / i_f if i_f > 1e-12 else 0.0))

    def current(self, x):
        return self._op["i_f"]

    def probes(self, x):
        o, n = self._op, self.name
        return {f"I({n})": o["i_f"], f"Ic({n})": o["ic"], f"Vce({n})": o["vce"], f"Vf({n})": o["vf"], f"ctr({n})": o["ctr"]}


register_default_attr(Photodiode, "light_spec")             # `.change t D1 value` sets the optical power
