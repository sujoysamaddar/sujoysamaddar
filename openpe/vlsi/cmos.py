"""Transistor-level CMOS: an alpha-power-law MOSFET for the circuit solver, gate builders, and the standard measurements.

    from openpe import Circuit
    from openpe.vlsi import tech, cmos
    t = tech.get("65nm")
    vtc = cmos.inverter_vtc(t)                 # VM, VIL, VIH, noise margins
    d = cmos.fo4_delay(t)                      # transistor-level FO4 inverter delay (ps)
    f = cmos.ring_oscillator_frequency(t, 11)  # 11-stage ring, Hz

The device is the Sakurai-Newton alpha-power-law model (``AlphaMOS``): drain current ``Idsat = Pc W Vov^alpha`` in saturation, a quadratic-like triode region below
``Vdsat = Pv Vov^(alpha/2)``, channel-length modulation, and a smooth sub-threshold tail from a softplus overdrive.  It is calibrated from a
:class:`openpe.vlsi.tech.Technology` so that the saturation current at ``Vgs = Vdd`` equals the node's ``Idsat`` per micron.  Gate and junction capacitances are added as
linear capacitors; there is no body effect, no short-channel threshold roll-off and no gate / junction leakage beyond the sub-threshold tail, so use it for delay,
transfer-curve and noise-margin studies, not for sign-off-grade leakage.
"""
import math

import numpy as np

from ..core.circuit import Circuit
from ..core.devices import GMIN, _lin_current
from ..core.elements import Capacitor, Element, _v

VT_THERMAL = 0.02585
SUBTHRESHOLD_N = 1.4


class AlphaMOS(Element):
    """Alpha-power-law MOSFET, drain d, gate g, source s (body tied to source); ``polarity`` 'nmos' or 'pmos'; width ``w`` in micrometres."""
    is_nonlinear = True

    def __init__(self, name, d, g, s, tech, polarity="nmos", w=None, vth_shift=0.0, drive_scale=1.0):
        super().__init__(name, d, g, s)
        pol = polarity.lower()
        if pol not in ("nmos", "pmos"):
            raise ValueError("polarity must be 'nmos' or 'pmos'")
        self.tech, self.p = tech, (1.0 if pol == "nmos" else -1.0)
        self.w = float(w if w is not None else tech.w_unit * (1.0 if pol == "nmos" else 2.0))
        self.vth = tech.vth + vth_shift
        self.alpha = tech.alpha
        idsat = (tech.idsat_n if pol == "nmos" else tech.idsat_p) * 1e-6 * drive_scale            # A per um
        vov_dd = tech.vdd - tech.vth
        self.pc = idsat / vov_dd ** self.alpha                                                 # A / (um V^alpha)
        self.kv = 0.5 * vov_dd / vov_dd ** (self.alpha / 2.0)                                  # Vdsat = 0.5 Vov at Vdd
        self.lam = tech.lambda_clm
        self.limited = False

    # -- model -----------------------------------------------------------------------------------
    def _vov(self, vgs):
        a = SUBTHRESHOLD_N * VT_THERMAL
        x = (vgs - self.vth) / a
        return a * (x if x > 40 else math.log1p(math.exp(x)))

    def _fwd(self, vgs, vds):
        vov = self._vov(vgs)
        idsat = self.pc * self.w * vov ** self.alpha
        vdsat = max(self.kv * vov ** (self.alpha / 2.0), 1e-4)
        if vds >= vdsat:
            return idsat * (1.0 + self.lam * (vds - vdsat))
        r = vds / vdsat
        return idsat * (2.0 - r) * r

    def current(self, x=None):
        return self._i

    def model(self, vgs, vds):
        """(Id, gm, gds) in the device's own sign convention (NMOS-like, Id from drain to source)."""
        def f(a, b):
            return self._fwd(a, b) if b >= 0 else -self._fwd(a - b, -b)
        i = f(vgs, vds)
        h = 1e-6
        gm = (f(vgs + h, vds) - f(vgs - h, vds)) / (2 * h)
        gds = (f(vgs, vds + h) - f(vgs, vds - h)) / (2 * h)
        return i + GMIN * vds, gm, gds + GMIN

    def expand(self):
        d, g, s = self.nodes
        c = self.tech.cg * 1e-15 * self.w
        return [self, Capacitor(f"{self.name}_cgs", g, s, 0.4 * c), Capacitor(f"{self.name}_cgd", g, d, 0.15 * c),
                Capacitor(f"{self.name}_cdb", d, "0", 0.25 * c)]

    def init(self, ctx):
        self.vgs_it = self.vds_it = 0.0
        self._i = 0.0

    def _terminal(self, x):
        d, g, s = self.idx
        vs = _v(x, s)
        return self.p * (_v(x, g) - vs), self.p * (_v(x, d) - vs)

    def stamp_nl(self, A, rhs, x, ctx):
        vgs_raw, vds_raw = self._terminal(x)
        dmax_g = 0.3 + 0.5 * abs(self.vgs_it - self.vth)
        dmax_d = 0.5 + 0.5 * abs(self.vds_it)
        vgs = self.vgs_it + max(-dmax_g, min(dmax_g, vgs_raw - self.vgs_it))
        vds = self.vds_it + max(-dmax_d, min(dmax_d, vds_raw - self.vds_it))
        self.limited = abs(vgs - vgs_raw) > 1e-12 or abs(vds - vds_raw) > 1e-12
        self.vgs_it, self.vds_it = vgs, vds
        i, gm, gds = self.model(vgs, vds)
        d, g, s = self.idx
        k = self.p * (i - gm * vgs - gds * vds)
        _lin_current(A, rhs, d, k, [(g, gm), (d, gds), (s, -(gm + gds))])
        _lin_current(A, rhs, s, -k, [(g, -gm), (d, -gds), (s, gm + gds)])

    def update(self, x, ctx):
        vgs, vds = self._terminal(x)
        self.vgs_it, self.vds_it = vgs, vds
        self._i = self.p * self.model(vgs, vds)[0]

    def probes(self, x):
        return {f"I({self.name})": self._i}


# ------------------------------------------------------------------------------------------------ gate builders
def add_inverter(c, name, a, y, vdd, tech, size=1.0, vss="0", **kw):
    """Static CMOS inverter: NMOS ``size * w_unit``, PMOS twice that.  ``kw`` goes to both devices (``vth_shift``, ``drive_scale``)."""
    c.add(AlphaMOS(f"{name}_n", y, a, vss, tech, "nmos", w=size * tech.w_unit, **kw),
          AlphaMOS(f"{name}_p", y, a, vdd, tech, "pmos", w=size * 2 * tech.w_unit, **kw))


def add_nand(c, name, inputs, y, vdd, tech, size=1.0, vss="0"):
    """NAND with series NMOS stack (each ``n * size`` wide to keep the pull-down drive) and parallel PMOS."""
    n = len(inputs)
    prev = y
    for k, a in enumerate(inputs):
        nxt = vss if k == n - 1 else f"{name}_x{k}"
        if k < n - 1:
            c.R(f"{name}_rx{k}", nxt, vss, 1e9)                            # keeps the floating stack node defined for the DC solver (1 nS, far below any leakage)
        c.add(AlphaMOS(f"{name}_n{k}", prev, a, nxt, tech, "nmos", w=size * n * tech.w_unit))
        prev = nxt
        c.add(AlphaMOS(f"{name}_p{k}", y, a, vdd, tech, "pmos", w=size * 2 * tech.w_unit))


def add_nor(c, name, inputs, y, vdd, tech, size=1.0, vss="0"):
    """NOR with parallel NMOS and a series PMOS stack (each ``2 n * size`` wide)."""
    n = len(inputs)
    prev = vdd
    for k, a in enumerate(inputs):
        nxt = y if k == n - 1 else f"{name}_x{k}"
        if k < n - 1:
            c.R(f"{name}_rx{k}", nxt, vdd, 1e9)
        c.add(AlphaMOS(f"{name}_p{k}", nxt, a, prev, tech, "pmos", w=size * 2 * n * tech.w_unit))
        prev = nxt
        c.add(AlphaMOS(f"{name}_n{k}", y, a, vss, tech, "nmos", w=size * tech.w_unit))


# ------------------------------------------------------------------------------------------------ measurements
def inverter_vtc(tech, size=1.0, points=201, pn_ratio=2.0):
    """DC transfer curve of an inverter: returns a dict with vin, vout, ``vm`` (switching threshold, Vin = Vout), ``vil``, ``vih`` (unity-gain points),
    ``vol``, ``voh`` and the noise margins ``nml = VIL - VOL`` and ``nmh = VOH - VIH``."""
    c = Circuit("inverter vtc")
    c.V("Vdd", "vdd", "0", tech.vdd)
    c.V("Vin", "a", "0", 0.0)
    c.add(AlphaMOS("Mn", "y", "a", "0", tech, "nmos", w=size * tech.w_unit), AlphaMOS("Mp", "y", "a", "vdd", tech, "pmos", w=size * pn_ratio * tech.w_unit))
    vin = np.linspace(0, tech.vdd, points)
    res = c.dc("Vin", vin)
    vout = np.array(res["V(y)"])
    gain = np.gradient(vout, vin)
    vm = float(np.interp(0.0, np.maximum.accumulate((vin - vout)), vin)) if False else float(vin[np.argmin(np.abs(vout - vin))])
    k = np.where(gain <= -1.0)[0]
    vil, vih = (float(vin[k[0]]), float(vin[k[-1]])) if len(k) else (vm, vm)
    vol, voh = float(vout[-1]), float(vout[0])
    return dict(vin=vin, vout=vout, vm=vm, vil=vil, vih=vih, vol=vol, voh=voh, nml=vil - vol, nmh=voh - vih, gain_max=float(-gain.min()))


def _crossings(t, y, level):
    """(rising, falling) interpolated crossing times of ``level``."""
    s = np.sign(y - level)
    out = []
    for sel in (np.where(np.diff(s) > 0)[0], np.where(np.diff(s) < 0)[0]):
        out.append(np.array([t[i] + (level - y[i]) * (t[i + 1] - t[i]) / (y[i + 1] - y[i]) for i in sel]))
    return out[0], out[1]


def fo4_delay(tech, fanout=4.0, dt=None):
    """Transistor-level FO4: an inverter driven by an inverter and loaded with ``fanout`` copies of itself (so each stage sees an effort of ``fanout``).
    Returns (tp_ps, tpHL_ps, tpLH_ps), measured at 50 % of the supply on the second input cycle."""
    from ..core.waveforms import Square
    c = Circuit("fo4")
    c.V("Vdd", "vdd", "0", tech.vdd)
    period = 100 * tech.fo4_ps * 1e-12
    c.V("Vin", "in", "0", Square(0.0, tech.vdd, 1.0 / period, 0.5, 0.0))
    add_inverter(c, "X0", "in", "a", "vdd", tech, size=1.0)           # shaping stage gives the DUT a realistic slew
    add_inverter(c, "X1", "a", "b", "vdd", tech, size=1.0)            # device under test
    add_inverter(c, "X2", "b", "c", "vdd", tech, size=fanout)         # load: ``fanout`` x the input capacitance of the DUT
    dt = dt or tech.fo4_ps * 1e-12 / 40
    res = c.simulate(dt, 2.2 * period)
    t, a, b = res.t, res["V(a)"], res["V(b)"]
    half = tech.vdd / 2
    a_r, a_f = _crossings(t, a, half)
    b_r, b_f = _crossings(t, b, half)
    t0 = period                                                       # second cycle: the first one carries start-up transients
    a_r, a_f, b_r, b_f = (x[x > t0] for x in (a_r, a_f, b_r, b_f))
    if not (len(a_r) and len(a_f) and len(b_r) and len(b_f)):
        raise RuntimeError("no transition found in the measured window")
    tphl = float(b_f[b_f > a_r[0]][0] - a_r[0])                       # b falls after a rises
    tplh = float(b_r[b_r > a_f[0]][0] - a_f[0])
    return 0.5e12 * (tphl + tplh), 1e12 * tphl, 1e12 * tplh


def ring_oscillator_frequency(tech, stages=5, cycles=6, dt=None):
    """Frequency (Hz) of an odd-length inverter ring measured in a transient simulation (analytic estimate: 1 / (2 N tp))."""
    if stages % 2 == 0 or stages < 3:
        raise ValueError("a ring oscillator needs an odd number of stages >= 3")
    c = Circuit("ring")
    c.V("Vdd", "vdd", "0", tech.vdd)
    for k in range(stages):
        add_inverter(c, f"X{k}", f"n{k}", f"n{(k + 1) % stages}", "vdd", tech, size=1.0)
    # kick-start: break symmetry with a brief initial condition on one node
    c.C("Ckick", "n0", "0", 1e-18, ic=tech.vdd)
    period_guess = 2 * stages * tech.fo4_ps * 1e-12 / 2.5
    dt = dt or period_guess / 400
    res = c.simulate(dt, cycles * period_guess * 2.5, initial="ic")
    t, v = res.t, res["V(n0)"]
    half = tech.vdd / 2
    idx = np.where(np.diff(np.sign(v - half)) > 0)[0]
    idx = idx[t[idx] > 0.3 * t[-1]]
    if len(idx) < 3:
        raise RuntimeError("the ring did not oscillate: lengthen the run")
    ts = [float(t[i] + (half - v[i]) * (t[i + 1] - t[i]) / (v[i + 1] - v[i])) for i in idx]
    return 1.0 / float(np.mean(np.diff(ts)))
