"""Analog / electronic devices: nonlinear semiconductors (Shockley diode,
Zener, BJT, MOSFET), SPICE controlled sources (E, G, F, H) and an
operational amplifier with gain-bandwidth and output-rail saturation.

Nonlinear devices are solved with Newton-Raphson: at every iteration
``stamp_nl`` stamps the device's linearisation (small-signal conductances
plus an equivalent current source) about the present solution estimate.
Junction voltages are limited between iterations (SPICE ``pnjlim``) so
the exponential characteristics converge from any starting point.
"""
import math

import numpy as np

from . import elements as el
from .elements import Capacitor, Element, Resistor, _v, stamp_g, stamp_i

K_BOLTZ = 1.380649e-23
Q_ELEC = 1.602176634e-19
GMIN = 1e-12


def thermal_voltage(temp_c=27.0):
    return K_BOLTZ * (temp_c + 273.15) / Q_ELEC


def pnjlim(vnew, vold, vt, vcrit):
    """SPICE junction-voltage limiting. Returns (limited_voltage, limited?)."""
    if vnew > vcrit and abs(vnew - vold) > 2 * vt:
        if vold > 0:
            arg = 1 + (vnew - vold) / vt
            vnew = vold + vt * math.log(arg) if arg > 0 else vcrit
        else:
            vnew = vt * math.log(vnew / vt)
        return vnew, True
    return vnew, False


def _exp(x):
    return math.exp(min(x, 200.0))


def _lin_current(A, rhs, node, const, terms):
    """Stamp a linearised current I = const + sum(coef * V[n]) flowing INTO
    the device at ``node`` (i.e. leaving the circuit node)."""
    if node < 0:
        return
    for n, g in terms:
        if n >= 0:
            A[node, n] += g
    rhs[node] -= const


# ---------------------------------------------------------------------------
# Diodes
# ---------------------------------------------------------------------------
def depletion_charge(v, c0, vj, m, fc):
    """SPICE junction depletion model: (charge, capacitance) of ``c0 / (1 - v/vj)^m``, continued linearly above ``fc * vj``."""
    if v < fc * vj:
        u = 1.0 - v / vj
        return c0 * vj / (1.0 - m) * (1.0 - u ** (1.0 - m)), c0 * u ** -m
    f1 = vj / (1.0 - m) * (1.0 - (1.0 - fc) ** (1.0 - m))
    f2 = (1.0 - fc) ** (1.0 + m)
    f3 = 1.0 - fc * (1.0 + m)
    q = c0 * (f1 + (f3 * (v - fc * vj) + m / (2.0 * vj) * (v * v - (fc * vj) ** 2)) / f2)
    return q, c0 / f2 * (f3 + m * v / vj)


class PNDiode(Element):
    """Shockley diode  i = Is (exp(v / (n Vt)) - 1)  with optional series
    resistance rs, junction capacitance cj and reverse breakdown bv (Zener).

    anode a, cathode k.  Probes: I(D), Vd(D).

    Charge storage (what makes a real diode recover slowly when it is switched off): ``tt`` is the transit time, the diffusion charge is ``tt * Id`` and
    its change is a current; ``cjo`` with ``vj``, ``m`` and ``fc`` is the SPICE voltage-dependent depletion capacitance ``cjo / (1 - v/vj)^m`` (linearised above
    ``fc * vj``), integrated as a charge.  Both use a backward-Euler companion model (also in trapezoidal runs).  ``cj`` remains a plain linear capacitance.
    """
    is_nonlinear = True

    def __init__(self, name, a, k, is_=1e-14, n=1.0, rs=0.0, bv=None, ibv=1e-3, cj=0.0, temp=27.0, tt=0.0, cjo=0.0, vj=0.7, m=0.5, fc=0.5):
        super().__init__(name, a, k)
        self.tt, self.cjo, self.vj, self.m, self.fc = float(tt), float(cjo), float(vj), float(m), float(fc)
        self._q_prev = 0.0
        self._i_cap = 0.0
        self.is_, self.n, self.rs, self.cj = float(is_), float(n), float(rs), float(cj)
        self.bv = None if bv is None else float(bv)
        self.ibv = float(ibv)
        self.vt = self.n * thermal_voltage(temp)
        self.vcrit = self.vt * math.log(self.vt / (math.sqrt(2) * self.is_))
        self.vcrit_z = self.vt * math.log(self.vt / (math.sqrt(2) * self.ibv))
        self.limited = False

    def expand(self):
        out = []
        a, k = self.nodes
        if self.rs:
            j = f"{self.name}#j"
            out.append(Resistor(f"{self.name}_rs", a, j, self.rs))
            self.nodes = [j, k]
        out.append(self)
        if self.cj:
            out.append(Capacitor(f"{self.name}_cj", self.nodes[0], k, self.cj))
        return out

    def init(self, ctx):
        self.vd_it = 0.0
        self._i = 0.0
        self._vd = 0.0

    def iv(self, vd):
        e = _exp(vd / self.vt)
        i = self.is_ * (e - 1.0) + GMIN * vd
        g = self.is_ / self.vt * e + GMIN
        if self.bv is not None:
            ez = _exp(-(vd + self.bv) / self.vt)
            i -= self.ibv * ez
            g += self.ibv / self.vt * ez
        return i, g

    def _depletion(self, v):
        """(charge, capacitance) of the depletion capacitance at junction voltage v."""
        return depletion_charge(v, self.cjo, self.vj, self.m, self.fc)

    def _charge(self, v, i):
        """(stored charge, d charge / d v) of the diode at junction voltage v and current i: diffusion plus depletion."""
        q, c = 0.0, 0.0
        if self.cjo:
            q, c = self._depletion(v)
        return q + self.tt * i, c

    def stamp_nl(self, A, rhs, x, ctx):
        vd, lim = pnjlim(self.voltage(x), self.vd_it, self.vt, self.vcrit)
        if self.bv is not None and not lim:
            vz, lim = pnjlim(-(vd + self.bv), -(self.vd_it + self.bv), self.vt, self.vcrit_z)
            if lim:
                vd = -vz - self.bv
        self.vd_it, self.limited = vd, lim
        i, g = self.iv(vd)
        if (self.tt or self.cjo) and ctx.method != "dc" and ctx.dt > 0:
            q, dq = self._charge(vd, i)
            i += (q - self._q_prev) / ctx.dt
            g += (self.tt * g + dq) / ctx.dt
        a, k = self.idx
        stamp_g(A, a, k, g)
        stamp_i(rhs, a, k, i - g * vd)

    def stamp_ac(self, Y, rhs, w, ctx):
        """Small-signal conductance at the operating point plus the capacitance of the stored charge, ``tt g + C_depletion(v)``."""
        super().stamp_ac(Y, rhs, w, ctx)
        if self.tt or self.cjo:
            vd = self.voltage(ctx.x)
            g = self.iv(vd)[1]
            c = self.tt * g + (self._depletion(vd)[1] if self.cjo else 0.0)
            a, k = self.idx
            stamp_g(Y, a, k, 1j * w * c)

    def update(self, x, ctx):
        self._vd = self.voltage(x)
        self._i = self.iv(self._vd)[0]
        if self.tt or self.cjo:
            q = self._charge(self._vd, self._i)[0]
            self._i_cap = (q - self._q_prev) / ctx.dt if ctx.method != "dc" and ctx.dt > 0 else 0.0     # displacement current of the stored charge
            self._q_prev = q
        self.vd_it = self._vd

    def current(self, x):
        return self._i + self._i_cap

    def probes(self, x):
        return {f"I({self.name})": self._i + self._i_cap, f"Vd({self.name})": self._vd}


def Zener(name, a, k, bv, ibv=1e-3, **kw):
    """Zener diode (anode a, cathode k) with breakdown voltage bv."""
    return PNDiode(name, a, k, bv=bv, ibv=ibv, **kw)


# ---------------------------------------------------------------------------
# Voltage-dependent capacitor
# ---------------------------------------------------------------------------
class VarCap(Element):
    """Nonlinear capacitor ``C(v) = c0 / (1 + v / vj)^m`` with ``v`` the voltage from ``a`` to ``b``: the capacitance *falls* as ``a`` goes positive (reverse bias of a junction whose cathode is ``a``), which is how
    a varactor and the drain-source output capacitance of a power MOSFET behave (``m`` about 0.5, ``vj`` a few volts: several-fold between 0 V and the bus voltage), and it sets the dead time and the
    soft-switching energy of a half bridge.  Below ``-fc * vj`` (forward) the curve continues linearly.  The charge ``q(v)`` is integrated with a backward-Euler companion model, so the charge drawn between two
    voltages equals ``q(v2) - q(v1)`` exactly; in DC it is open and in AC it is ``C`` at the operating voltage.  Probes: ``I(name)``, ``C(name)`` (present capacitance), ``Q(name)`` (stored charge).
    """
    is_nonlinear = True

    def __init__(self, name, a, b, c0, vj=0.7, m=0.5, fc=0.5):
        super().__init__(name, a, b)
        if c0 <= 0 or vj <= 0 or not 0 < m < 1 or not 0 < fc < 1:
            raise ValueError(f"{name}: need c0 > 0, vj > 0, 0 < m < 1 and 0 < fc < 1")
        self.c0, self.vj, self.m, self.fc = float(c0), float(vj), float(m), float(fc)
        self._q_prev = 0.0
        self._i = self._v = 0.0

    def charge(self, v):
        """(stored charge, capacitance) at voltage v: the junction depletion model evaluated at ``-v``."""
        q, c = depletion_charge(-v, self.c0, self.vj, self.m, self.fc)
        return -q, c

    def init(self, ctx):
        self._q_prev = 0.0

    def stamp_nl(self, A, rhs, x, ctx):
        if ctx.method == "dc" or ctx.dt <= 0:
            return
        v = self.voltage(x)
        q, c = self.charge(v)
        g = c / ctx.dt
        a, b = self.idx
        stamp_g(A, a, b, g)
        stamp_i(rhs, a, b, (q - self._q_prev) / ctx.dt - g * v)

    def stamp_ac(self, Y, rhs, w, ctx):
        a, b = self.idx
        stamp_g(Y, a, b, 1j * w * self.charge(self.voltage(ctx.x))[1])

    def update(self, x, ctx):
        v = self.voltage(x)
        q = self.charge(v)[0]
        self._i = (q - self._q_prev) / ctx.dt if ctx.method != "dc" and ctx.dt > 0 else 0.0
        self._q_prev = q
        self._v = v

    def current(self, x):
        return self._i

    def probes(self, x):
        q, c = self.charge(self._v)
        return {f"I({self.name})": self._i, f"C({self.name})": c, f"Q({self.name})": q}


# ---------------------------------------------------------------------------
# Relay / contactor
# ---------------------------------------------------------------------------
class _RelayContact(el._Switching):
    """The contact of a :class:`Relay`: closes when the coil current reaches ``i_pull`` and opens again when it falls to ``i_drop`` (hysteresis)."""

    def __init__(self, name, a, b, coil, i_pull, i_drop, ron, roff):
        super().__init__(name, a, b, ron, roff)
        self.coil, self.i_pull, self.i_drop = coil, float(i_pull), float(i_drop)
        self.kc = -1

    def resolve(self, lookup):
        coil = lookup(self.coil)
        if not coil.br:
            raise ValueError(f"{self.name}: the coil {self.coil!r} has no branch current")
        self.kc = coil.br[0]

    def violation(self, x, ctx):
        i = abs(float(x[self.kc]))
        if self.on:
            return max(0.0, self.i_drop - i)
        return max(0.0, i - self.i_pull)

    def probes(self, x):
        return {f"I({self.name})": self._i, f"S({self.name})": 1.0 if self.on else 0.0}


class Relay(Element):
    """Electromechanical relay / contactor: a coil (``rcoil`` in series with ``lcoil``) between ``c1`` and ``c2`` and a contact between ``a`` and ``b`` (on resistance ``ron``, off ``roff``).

    The contact closes when the coil current reaches ``i_pull`` and opens when it falls to ``i_drop`` (below ``i_pull``), so it chatters neither on a noisy supply nor on a slow ramp and it
    drops out later than it pulls in; the coil's inductance gives the operate time, its resistance the holding current.  Probes: ``I(RLY)`` contact current, ``S(RLY)`` (1 closed, 0 open),
    ``I(RLY_coil)`` coil current.  Mechanical bounce and contact arcing are not modelled; the contact conducts in both directions, so AC loads work.
    """

    def __init__(self, name, c1, c2, a, b, rcoil=100.0, lcoil=50e-3, i_pull=40e-3, i_drop=20e-3, ron=10e-3, roff=1e9):
        super().__init__(name, c1, c2, a, b)
        if rcoil <= 0 or lcoil <= 0 or i_pull <= 0 or not 0 < i_drop < i_pull:
            raise ValueError(f"{name}: need rcoil, lcoil > 0 and 0 < i_drop < i_pull")
        self.rcoil, self.lcoil, self.i_pull, self.i_drop, self.ron, self.roff = map(float, (rcoil, lcoil, i_pull, i_drop, ron, roff))

    def expand(self):
        c1, c2, a, b = self.nodes
        n = self.name
        return [Resistor(f"{n}_Rc", c1, f"{n}#x", self.rcoil), el.Inductor(f"{n}_coil", f"{n}#x", c2, self.lcoil),
                _RelayContact(n, a, b, f"{n}_coil", self.i_pull, self.i_drop, self.ron, self.roff)]


# ---------------------------------------------------------------------------
# Junction FET
# ---------------------------------------------------------------------------
class JFET(Element):
    """Junction FET (Shichman-Hodges): nodes drain d, gate g, source s; polarity ``njf`` or ``pjf``.

    ``Id = beta (Vgs - Vto)^2 (1 + lam Vds)`` in saturation and ``beta Vds (2 (Vgs - Vto) - Vds)`` in the triode region, with ``Vto`` negative for an n-channel depletion device
    (``Idss = beta Vto^2`` at ``Vgs = 0``).  The gate is a pair of PN junctions to the source and the drain (``is_``): reverse leakage is ``2 is_``, and the gate conducts when it is driven
    about 0.6 V towards the channel.  Built from a square-law MOSFET core and two diodes when the circuit is compiled; the core keeps the name, so ``I(J1)`` is the drain current.
    """

    def __init__(self, name, d, g, s, polarity="njf", vto=-2.0, beta=1e-4, lam=0.0, is_=1e-14):
        super().__init__(name, d, g, s)
        pol = polarity.lower()
        if pol not in ("njf", "pjf"):
            raise ValueError(f"{name}: polarity must be 'njf' or 'pjf'")
        self.polarity, self.beta, self.lam, self.is_ = pol, float(beta), float(lam), float(is_)
        self.vto = float(vto) if vto is not None else -2.0
        if (pol == "njf" and self.vto >= 0) or (pol == "pjf" and self.vto <= 0):
            raise ValueError(f"{name}: the pinch-off voltage must be negative for an n-channel and positive for a p-channel device (depletion mode)")
        if self.beta <= 0:
            raise ValueError(f"{name}: beta must be > 0")

    def expand(self):
        d, g, s = self.nodes
        n = self.name
        n_ch = self.polarity == "njf"
        core = MOSFET(n, d, g, s, "nmos" if n_ch else "pmos", vto=self.vto, kp=2.0 * self.beta, lam=self.lam)
        if n_ch:                                                 # gate is the anode of both junctions
            return [core, PNDiode(f"{n}_gs", g, s, is_=self.is_), PNDiode(f"{n}_gd", g, d, is_=self.is_)]
        return [core, PNDiode(f"{n}_gs", s, g, is_=self.is_), PNDiode(f"{n}_gd", d, g, is_=self.is_)]


# ---------------------------------------------------------------------------
# Varistor (MOV) and thermistor
# ---------------------------------------------------------------------------
class Varistor(Element):
    """Metal-oxide varistor / surge arrester: a symmetric power-law resistor ``i = iref (|v| / vref)^alpha sign(v)``.

    ``vref`` is the voltage at which ``iref`` flows (the nameplate varistor voltage at 1 mA, or the clamping voltage at a rated surge current), ``alpha`` the nonlinearity exponent
    (25 to 40 for zinc oxide, about 5 for silicon carbide).  Below about half of ``vref`` it is an open circuit for practical purposes; above it, it clamps: a ten-fold current rise
    raises the voltage by only ``10^(1/alpha)`` (about 8 % for alpha = 30).  A small leakage conductance keeps the Newton iteration well conditioned.  Probes: ``I(MOV)``, ``Vd(MOV)``, ``P(MOV)``.
    The energy absorbed is the time integral of ``P``; there is no thermal model.
    """
    is_nonlinear = True

    def __init__(self, name, a, b, vref, iref=1e-3, alpha=30.0):
        super().__init__(name, a, b)
        if vref <= 0 or iref <= 0 or alpha < 1:
            raise ValueError(f"{name}: vref and iref must be > 0 and alpha >= 1")
        self.vref, self.iref, self.alpha = float(vref), float(iref), float(alpha)
        self.g_leak = self.iref / self.vref * 1e-6
        self.v_it = 0.0
        self._v = self._i = 0.0

    def iv(self, v):
        x = abs(v) / self.vref
        i = self.iref * x ** self.alpha
        g = self.alpha * i / abs(v) if v else 0.0
        return math.copysign(i, v) + self.g_leak * v, g + self.g_leak

    def init(self, ctx):
        self.v_it = 0.0

    def stamp_nl(self, A, rhs, x, ctx):
        v_raw = self.voltage(x)
        step = 0.3 * self.vref                                   # a power law this steep needs damped Newton steps
        v = self.v_it + max(-step, min(step, v_raw - self.v_it))
        self.limited = abs(v - v_raw) > 1e-12
        self.v_it = v
        i, g = self.iv(v)
        a, b = self.idx
        stamp_g(A, a, b, g)
        stamp_i(rhs, a, b, i - g * v)

    def update(self, x, ctx):
        self._v = self.voltage(x)
        self._i = self.iv(self._v)[0]
        self.v_it = self._v

    def current(self, x):
        return self._i

    def probes(self, x):
        return {f"I({self.name})": self._i, f"Vd({self.name})": self._v, f"P({self.name})": self._i * self._v}


class Thermistor(Element):
    """NTC (``b > 0``, falling resistance with temperature) or PTC thermistor, ``R(T) = r25 exp(b (1/T - 1/298.15))`` with T in kelvin.

    The temperature is the circuit temperature of :meth:`Circuit.set_temperature` / ``.temp`` unless ``temp`` fixes it (degC).  Pass a negative ``b`` for a PTC trend.
    Self-heating is not modelled; use :func:`openpe.analysis.electrothermal` style iteration (or ``set_value``) to include it.
    """

    def __init__(self, name, a, b_node, r25, b=3950.0, temp=None):
        super().__init__(name, a, b_node)
        if r25 <= 0:
            raise ValueError(f"{name}: r25 must be > 0")
        self.r25, self.b, self.temp = float(r25), float(b), temp
        self.r = self.r25

    def set_temperature(self, temp_c):
        t = (self.temp if self.temp is not None else temp_c) + 273.15
        self.r = self.r25 * math.exp(self.b * (1.0 / t - 1.0 / 298.15))

    def stamp_A(self, A, ctx):
        stamp_g(A, self.idx[0], self.idx[1], 1.0 / self.r)

    def current(self, x):
        return self.voltage(x) / self.r


# ---------------------------------------------------------------------------
# Real inductor and capacitor (parasitic macromodels)
# ---------------------------------------------------------------------------
class RealInductor(Element):
    """Inductor with its parasitics: series winding resistance ``dcr``, parallel winding capacitance ``cp`` (which sets the self-resonance
    ``1 / (2 pi sqrt(L cp))``) and a parallel loss resistance ``rp`` standing for core and proximity loss (a high-frequency damping of the resonance).

    Built from ordinary primitives when the circuit is compiled; the inductor itself keeps the name, so ``I(L1)`` is the current in the ideal inductance, not the terminal current.
    """

    def __init__(self, name, a, b, l, dcr=0.0, cp=0.0, rp=0.0, ic=0.0):
        super().__init__(name, a, b)
        self.l, self.dcr, self.cp, self.rp, self.ic = float(l), float(dcr), float(cp), float(rp), float(ic)
        if self.l <= 0:
            raise ValueError(f"{name}: inductance must be > 0")

    def expand(self):
        from .elements import Inductor
        a, b = self.nodes
        n = self.name
        out, x = [], a
        if self.dcr > 0:
            x = f"{n}#x"
            out.append(Resistor(f"{n}_dcr", a, x, self.dcr))
        out.append(Inductor(n, x, b, self.l, self.ic))
        if self.rp > 0:
            out.append(Resistor(f"{n}_rp", x, b, self.rp))
        if self.cp > 0:
            out.append(Capacitor(f"{n}_cp", a, b, self.cp))
        return out


class RealCapacitor(Element):
    """Capacitor with its parasitics: equivalent series resistance ``esr``, series inductance ``esl`` (series resonance ``1 / (2 pi sqrt(esl C))``, impedance ``esr`` there) and a parallel leakage
    resistance ``rleak``.  The capacitor keeps the name (``V`` across it is the ideal capacitor's voltage, not the terminal voltage); ``ic`` is its initial voltage."""

    def __init__(self, name, a, b, c, esr=0.0, esl=0.0, rleak=0.0, ic=0.0):
        super().__init__(name, a, b)
        self.c, self.esr, self.esl, self.rleak, self.ic = float(c), float(esr), float(esl), float(rleak), float(ic)
        if self.c <= 0:
            raise ValueError(f"{name}: capacitance must be > 0")

    def expand(self):
        from .elements import Inductor
        a, b = self.nodes
        n = self.name
        out, x = [], a
        if self.esl > 0:
            y = f"{n}#l"
            out.append(Inductor(f"{n}_esl", x, y, self.esl))
            x = y
        if self.esr > 0:
            y = f"{n}#r"
            out.append(Resistor(f"{n}_esr", x, y, self.esr))
            x = y
        out.append(Capacitor(n, x, b, self.c, self.ic))
        if self.rleak > 0:
            out.append(Resistor(f"{n}_rleak", x, b, self.rleak))
        return out


# ---------------------------------------------------------------------------
# Lossless transmission line
# ---------------------------------------------------------------------------
class TransmissionLine(Element):
    """Lossless transmission line (method of characteristics), single-ended: port 1 at node ``p1``, port 2 at node ``p2``, both against ground.

    ``z0`` characteristic impedance (ohm), ``td`` one-way delay (s).  Each port is a conductance ``1/Z0`` in parallel with a current source carrying the wave that left
    the other end ``td`` ago: ``i1(t) = v1(t)/Z0 - [v2(t - td)/Z0 + i2(t - td)]`` (currents flow into the line), so the line gives exact delay, reflections and ringing for any
    termination.  The delay is interpolated linearly between time steps and must be at least one step.  DC: a straight connection; AC: the exact two-port
    ``Y11 = Y22 = -j cot(theta) / Z0``, ``Y12 = j / (Z0 sin theta)`` with ``theta = w td``.  Probes: ``I1(T)``, ``I2(T)`` (into each port).  Loss is not modelled: add series
    resistors at the ends for a lossy cable.

    ``r`` is the total series resistance of the conductors (ohm): it is lumped as ``r / 2`` at each end of the lossless core, which is accurate while the loss is small
    (``r`` much less than ``z0``; the attenuation is about ``r / (2 z0)`` of the amplitude per one-way trip).  ``I1`` / ``I2`` then are the terminal currents.
    """
    G_DC = 1e6

    def __init__(self, name, p1, p2, z0=50.0, td=1e-9, r=0.0):
        super().__init__(name, p1, p2)
        if z0 <= 0 or td <= 0 or r < 0:
            raise ValueError(f"{name}: z0 and td must be > 0 and r >= 0")
        self.z0, self.td, self.r = float(z0), float(td), float(r)
        self._t, self._v1, self._i1, self._v2, self._i2 = [], [], [], [], []
        self._n = 0
        self._now = (0.0, 0.0, 0.0, 0.0)

    def expand(self):
        if self.r <= 0:
            return [self]
        a, b = self.nodes
        n = self.name
        return [Resistor(f"{n}_r1", a, f"{n}#a", self.r / 2.0), TransmissionLine(n, f"{n}#a", f"{n}#b", self.z0, self.td), Resistor(f"{n}_r2", f"{n}#b", b, self.r / 2.0)]

    def init(self, ctx):
        self._t, self._v1, self._i1, self._v2, self._i2 = [], [], [], [], []
        self._n = 0

    def stamp_A(self, A, ctx):
        a, b = self.idx
        if ctx.method == "dc":
            stamp_g(A, a, b, self.G_DC)
            return
        g = 1.0 / self.z0
        stamp_g(A, a, -1, g)
        stamp_g(A, b, -1, g)

    def _past(self, t):
        """Interpolated (v1, i1, v2, i2) at time ``t`` (the first stored sample, or rest, before the start)."""
        n = self._n
        if n == 0:
            return 0.0, 0.0, 0.0, 0.0
        if t <= self._t[0]:
            return self._v1[0], self._i1[0], self._v2[0], self._i2[0]
        import bisect
        k = min(bisect.bisect_right(self._t, t, 0, n), n - 1)
        t0, t1 = self._t[k - 1], self._t[k]
        f = 0.0 if t1 == t0 else min(max((t - t0) / (t1 - t0), 0.0), 1.0)
        lerp = lambda arr: arr[k - 1] + f * (arr[k] - arr[k - 1])
        return lerp(self._v1), lerp(self._i1), lerp(self._v2), lerp(self._i2)

    def stamp_b(self, rhs, ctx):
        if ctx.method == "dc":
            return
        if self.td < ctx.dt * (1.0 - 1e-9):
            raise ValueError(f"{self.name}: the line delay {self.td:g} s is shorter than the time step {ctx.dt:g} s")
        del self._t[self._n:], self._v1[self._n:], self._i1[self._n:], self._v2[self._n:], self._i2[self._n:]
        v1, i1, v2, i2 = self._past(ctx.t - self.td)
        a, b = self.idx
        stamp_i(rhs, -1, a, v2 / self.z0 + i2)                          # wave arriving at port 1 from the far end
        stamp_i(rhs, -1, b, v1 / self.z0 + i1)

    def update(self, x, ctx):
        a, b = self.idx
        v1, v2 = _v(x, a), _v(x, b)
        if ctx.method == "dc":
            i1 = self.G_DC * (v1 - v2)
            i2 = -i1
        else:
            h1 = self._past(ctx.t - self.td)
            i1 = v1 / self.z0 - (h1[2] / self.z0 + h1[3])
            i2 = v2 / self.z0 - (h1[0] / self.z0 + h1[1])
        del self._t[self._n:], self._v1[self._n:], self._i1[self._n:], self._v2[self._n:], self._i2[self._n:]
        for arr, val in ((self._t, ctx.t), (self._v1, v1), (self._i1, i1), (self._v2, v2), (self._i2, i2)):
            arr.append(val)
        self._n = len(self._t)
        self._now = (v1, i1, v2, i2)

    def stamp_ac(self, Y, rhs, w, ctx):
        a, b = self.idx
        theta = w * self.td - 1e-9j                                      # a hair of loss keeps theta = k pi finite
        y11 = -1j / (np.tan(theta) * self.z0)
        y12 = 1j / (self.z0 * np.sin(theta))
        for r, c_, v in ((a, a, y11), (b, b, y11), (a, b, y12), (b, a, y12)):
            if r >= 0 and c_ >= 0:
                Y[r, c_] += v

    def current(self, x):
        return self._now[1]

    def probes(self, x):
        return {f"I1({self.name})": self._now[1], f"I2({self.name})": self._now[3]}


# ---------------------------------------------------------------------------
# Bipolar junction transistor
# ---------------------------------------------------------------------------
class BJT(Element):
    """Ebers-Moll (transport) bipolar transistor with Early effect.

    nodes: collector c, base b, emitter e;  polarity 'npn' or 'pnp'.
    Parameters: is_ (A), bf, br, vaf (Early voltage, V; None = infinite),
    cje / cjc (linear junction capacitances).
    Probes: I(Q)=Ic, Ib(Q), Vbe(Q), Vce(Q), P(Q), gm(Q).
    """
    is_nonlinear = True

    def __init__(self, name, c, b, e, polarity="npn", is_=1e-15, bf=100.0, br=1.0, vaf=None,
                 cje=0.0, cjc=0.0, temp=27.0, kf=0.0, af=1.0, tf=0.0, tr=0.0, vje=None, mje=0.33, vjc=None, mjc=0.33, fc=0.5):
        super().__init__(name, c, b, e)
        self.tf, self.tr, self.fc = float(tf), float(tr), float(fc)
        self.vje = None if vje is None else float(vje)         # giving vje / vjc makes cje / cjc voltage dependent (SPICE model); without them they stay linear
        self.vjc = None if vjc is None else float(vjc)
        self.mje, self.mjc = float(mje), float(mjc)
        self._qbe_prev = self._qbc_prev = 0.0
        pol = polarity.lower()
        if pol not in ("npn", "pnp"):
            raise ValueError(f"{name}: polarity must be 'npn' or 'pnp'")
        self.p = 1.0 if pol == "npn" else -1.0
        self.is_, self.beta_f, self.beta_r = float(is_), float(bf), float(br)
        self.vaf = None if vaf in (None, 0) else float(vaf)
        self.cje, self.cjc = float(cje), float(cjc)
        self.kf, self.af = float(kf), float(af)               # flicker noise: base-current PSD kf * Ib^af / f
        self.vt = thermal_voltage(temp)
        self.vcrit = self.vt * math.log(self.vt / (math.sqrt(2) * self.is_))
        self.limited = False

    def expand(self):
        c, b, e = self.nodes
        out = [self]
        if self.cje and self.vje is None:
            out.append(Capacitor(f"{self.name}_cje", b, e, self.cje))
        if self.cjc and self.vjc is None:
            out.append(Capacitor(f"{self.name}_cjc", b, c, self.cjc))
        return out

    def init(self, ctx):
        self.vbe_it = self.vbc_it = 0.0
        self._op = dict(ic=0.0, ib=0.0, vbe=0.0, vce=0.0, gm=0.0)

    def _model(self, vbe, vbc):
        ef, er = _exp(vbe / self.vt), _exp(vbc / self.vt)
        i_f, i_r = self.is_ * (ef - 1), self.is_ * (er - 1)
        gif, gir = self.is_ / self.vt * ef, self.is_ / self.vt * er
        q = 1.0 - vbc / self.vaf if self.vaf else 1.0
        ict = (i_f - i_r) * q
        ic = ict - i_r / self.beta_r
        ib = i_f / self.beta_f + i_r / self.beta_r + GMIN * (vbe + vbc)
        gc1 = gif * q
        gc2 = -gir * q - gir / self.beta_r - ((i_f - i_r) / self.vaf if self.vaf else 0.0)
        gb1 = gif / self.beta_f + GMIN
        gb2 = gir / self.beta_r + GMIN
        return ic, ib, gc1, gc2, gb1, gb2

    def _junctions(self, x):
        c, b, e = self.idx
        vb = _v(x, b)
        return self.p * (vb - _v(x, e)), self.p * (vb - _v(x, c))

    def stamp_nl(self, A, rhs, x, ctx):
        vbe_raw, vbc_raw = self._junctions(x)
        vbe, l1 = pnjlim(vbe_raw, self.vbe_it, self.vt, self.vcrit)
        vbc, l2 = pnjlim(vbc_raw, self.vbc_it, self.vt, self.vcrit)
        self.vbe_it, self.vbc_it, self.limited = vbe, vbc, (l1 or l2)
        ic, ib, gc1, gc2, gb1, gb2 = self._model(vbe, vbc)
        c, b, e = self.idx
        p = self.p
        if self._has_charge and ctx.method != "dc" and ctx.dt > 0:
            self._stamp_charge(A, rhs, vbe, vbc, ctx.dt)
        kc = p * (ic - gc1 * vbe - gc2 * vbc)
        kb = p * (ib - gb1 * vbe - gb2 * vbc)
        # I = k + g1*(Vb - Ve) + g2*(Vb - Vc)
        _lin_current(A, rhs, c, kc, [(b, gc1 + gc2), (e, -gc1), (c, -gc2)])
        _lin_current(A, rhs, b, kb, [(b, gb1 + gb2), (e, -gb1), (c, -gb2)])
        _lin_current(A, rhs, e, -(kc + kb), [(b, -(gc1 + gc2 + gb1 + gb2)), (e, gc1 + gb1), (c, gc2 + gb2)])

    @property
    def _has_charge(self):
        return bool(self.tf or self.tr or (self.cje and self.vje is not None) or (self.cjc and self.vjc is not None))

    def _charges(self, vbe, vbc):
        """(q_be, C_be, q_bc, C_bc): depletion charge of each junction (when voltage dependent) plus the forward / reverse diffusion charge ``tf i_f`` / ``tr i_r``."""
        ef, er = _exp(vbe / self.vt), _exp(vbc / self.vt)
        i_f, i_r = self.is_ * (ef - 1), self.is_ * (er - 1)
        gif, gir = self.is_ / self.vt * ef, self.is_ / self.vt * er
        qbe, cbe, qbc, cbc = self.tf * i_f, self.tf * gif, self.tr * i_r, self.tr * gir
        if self.cje and self.vje is not None:
            q, c = depletion_charge(vbe, self.cje, self.vje, self.mje, self.fc)
            qbe, cbe = qbe + q, cbe + c
        if self.cjc and self.vjc is not None:
            q, c = depletion_charge(vbc, self.cjc, self.vjc, self.mjc, self.fc)
            qbc, cbc = qbc + q, cbc + c
        return qbe, cbe, qbc, cbc

    def _stamp_charge(self, A, rhs, vbe, vbc, dt):
        """Backward-Euler companion of the two junction charges (base-emitter and base-collector capacitors)."""
        c, b, e = self.idx
        qbe, cbe, qbc, cbc = self._charges(vbe, vbc)
        p = self.p
        for n2, q, qp, cap, vj in ((e, qbe, self._qbe_prev, cbe, vbe), (c, qbc, self._qbc_prev, cbc, vbc)):
            g = cap / dt
            stamp_g(A, b, n2, g)
            stamp_i(rhs, b, n2, p * (q - qp) / dt - g * p * vj)

    def stamp_ac(self, Y, rhs, w, ctx):
        super().stamp_ac(Y, rhs, w, ctx)
        if self._has_charge:
            c, b, e = self.idx
            vbe, vbc = self._junctions(ctx.x)
            _, cbe, _, cbc = self._charges(vbe, vbc)
            stamp_g(Y, b, e, 1j * w * cbe)
            stamp_g(Y, b, c, 1j * w * cbc)

    def update(self, x, ctx):
        vbe, vbc = self._junctions(x)
        self.vbe_it, self.vbc_it = vbe, vbc
        if self._has_charge:
            self._qbe_prev, _, self._qbc_prev, _ = self._charges(vbe, vbc)
        ic, ib, gc1, _, _, _ = self._model(vbe, vbc)
        c, b, e = self.idx
        self._op = dict(ic=self.p * ic, ib=self.p * ib, vbe=self.p * vbe,
                        vce=_v(x, c) - _v(x, e), gm=gc1)

    def current(self, x):
        return self._op["ic"]

    def probes(self, x):
        o, n = self._op, self.name
        return {f"I({n})": o["ic"], f"Ib({n})": o["ib"], f"Vbe({n})": o["vbe"], f"Vce({n})": o["vce"],
                f"P({n})": o["vce"] * o["ic"] + o["vbe"] * o["ib"], f"gm({n})": o["gm"]}


# ---------------------------------------------------------------------------
# MOSFET (level 1, Shichman-Hodges)
# ---------------------------------------------------------------------------
class MOSFET(Element):
    """Level-1 (square-law) MOSFET, body tied to source.

    nodes: drain d, gate g, source s;  polarity 'nmos' or 'pmos'.
    vto  : threshold voltage (SPICE sign convention: negative for PMOS)
    kp   : transconductance parameter (A/V^2); beta = kp * w / l
    lam  : channel-length modulation (1/V)
    Probes: I(M)=Id (into drain), Vgs(M), Vds(M), gm(M), gds(M), P(M), region(M)
    (0 = cut-off, 1 = triode, 2 = saturation).
    """
    is_nonlinear = True

    def __init__(self, name, d, g, s, polarity="nmos", vto=None, kp=2e-5, w=1.0, l=1.0, lam=0.0,
                 cgs=0.0, cgd=0.0, kf=0.0, af=1.0, gamma=2.0 / 3.0, nsub=None):
        super().__init__(name, d, g, s)
        self.nsub = None if nsub in (None, 0) else float(nsub)          # weak-inversion slope factor: None keeps the sharp square-law cut-off
        pol = polarity.lower()
        if pol not in ("nmos", "pmos"):
            raise ValueError(f"{name}: polarity must be 'nmos' or 'pmos'")
        self.p = 1.0 if pol == "nmos" else -1.0
        if vto is None:
            vto = 1.0 * self.p
        self.vth = self.p * float(vto)
        self.beta = float(kp) * float(w) / float(l)
        self.lam = float(lam)
        self.cgs, self.cgd = float(cgs), float(cgd)
        self.kf, self.af, self.gamma = float(kf), float(af), float(gamma)    # noise: channel 4kT gamma gm, flicker kf * Id^af / f
        self.limited = False

    def expand(self):
        d, g, s = self.nodes
        out = [self]
        if self.cgs:
            out.append(Capacitor(f"{self.name}_cgs", g, s, self.cgs))
        if self.cgd:
            out.append(Capacitor(f"{self.name}_cgd", g, d, self.cgd))
        return out

    def init(self, ctx):
        self.vgs_it = self.vds_it = 0.0
        self._op = dict(id=0.0, vgs=0.0, vds=0.0, gm=0.0, gds=0.0, region=0)

    def _fwd(self, vgs, vds):
        vov = vgs - self.vth
        if self.nsub is not None:
            return self._fwd_smooth(vov, vds)
        if vov <= 0:
            return 0.0, 0.0, 0.0, 0
        cl = 1 + self.lam * vds
        if vds < vov:
            core = vov * vds - 0.5 * vds * vds
            return (self.beta * core * cl, self.beta * vds * cl,
                    self.beta * (vov - vds) * cl + self.beta * core * self.lam, 1)
        return (0.5 * self.beta * vov * vov * cl, self.beta * vov * cl,
                0.5 * self.beta * vov * vov * self.lam, 2)

    def _veff(self, vov):
        """Smooth overdrive ``2 n Vt ln(1 + exp(vov / (2 n Vt)))`` and its derivative (a sigmoid): equal to ``vov`` well above threshold, exponentially small below."""
        nvt = 2.0 * self.nsub * 0.02585              # veff ~ exp(vov / (2 n Vt)) and the current goes with veff^2: one decade per n Vt ln 10
        x = vov / nvt
        if x > 40.0:
            return vov, 1.0
        if x < -40.0:
            e = math.exp(x)
            return nvt * e, e
        return nvt * math.log1p(math.exp(x)), 1.0 / (1.0 + math.exp(-x))

    def _fwd_smooth(self, vov, vds):
        """Weak inversion: ``Id = beta / 2 (veff(vov)^2 - veff(vov - vds)^2)``, which is the square law in strong inversion (triode and saturation) and an exponential in weak inversion, one decade per
        ``nsub * 60 mV`` at room temperature and vanishing with ``1 - exp(-vds / n Vt)`` at small drain voltage; smooth in both voltages."""
        v1, s1 = self._veff(vov)
        v2, s2 = self._veff(vov - vds)
        cl = 1 + self.lam * vds
        core = 0.5 * self.beta * (v1 * v1 - v2 * v2)
        return (core * cl, self.beta * (v1 * s1 - v2 * s2) * cl, self.beta * v2 * s2 * cl + core * self.lam, 1 if vds < vov else 2)

    def model(self, vgs, vds):
        """Drain current (d->s, NMOS orientation) and its derivatives."""
        if vds >= 0:
            i, gm, gds, reg = self._fwd(vgs, vds)
        else:  # source and drain exchange roles
            i2, gm2, gds2, reg = self._fwd(vgs - vds, -vds)
            i, gm, gds = -i2, -gm2, gm2 + gds2
        return i + GMIN * vds, gm, gds + GMIN, reg

    def _terminal(self, x):
        d, g, s = self.idx
        vs = _v(x, s)
        return self.p * (_v(x, g) - vs), self.p * (_v(x, d) - vs)

    def stamp_nl(self, A, rhs, x, ctx):
        vgs_raw, vds_raw = self._terminal(x)
        # simple FET step limiting
        dmax_g = 0.5 + 0.5 * abs(self.vgs_it - self.vth)
        dmax_d = 1.0 + 0.5 * abs(self.vds_it)
        vgs = self.vgs_it + max(-dmax_g, min(dmax_g, vgs_raw - self.vgs_it))
        vds = self.vds_it + max(-dmax_d, min(dmax_d, vds_raw - self.vds_it))
        self.limited = abs(vgs - vgs_raw) > 1e-12 or abs(vds - vds_raw) > 1e-12
        self.vgs_it, self.vds_it = vgs, vds
        i, gm, gds, _ = self.model(vgs, vds)
        d, g, s = self.idx
        k = self.p * (i - gm * vgs - gds * vds)
        # Id(into drain) = k + gm*(Vg - Vs) + gds*(Vd - Vs)
        _lin_current(A, rhs, d, k, [(g, gm), (d, gds), (s, -(gm + gds))])
        _lin_current(A, rhs, s, -k, [(g, -gm), (d, -gds), (s, gm + gds)])

    def update(self, x, ctx):
        vgs, vds = self._terminal(x)
        self.vgs_it, self.vds_it = vgs, vds
        i, gm, gds, reg = self.model(vgs, vds)
        self._op = dict(id=self.p * i, vgs=self.p * vgs, vds=self.p * vds, gm=gm, gds=gds, region=reg)

    def current(self, x):
        return self._op["id"]

    def probes(self, x):
        o, n = self._op, self.name
        return {f"I({n})": o["id"], f"Vgs({n})": o["vgs"], f"Vds({n})": o["vds"], f"gm({n})": o["gm"],
                f"gds({n})": o["gds"], f"P({n})": o["vds"] * o["id"], f"region({n})": float(o["region"])}


# ---------------------------------------------------------------------------
# Controlled sources (SPICE E, G, F, H)
# ---------------------------------------------------------------------------
def _stamp_vsrc_kcl(A, k, a, b):
    if a >= 0:
        A[a, k] += 1
        A[k, a] += 1
    if b >= 0:
        A[b, k] -= 1
        A[k, b] -= 1


class VCVS(Element):
    """E: V(o+, o-) = gain * V(i+, i-)."""
    n_branch = 1

    def __init__(self, name, op, on, ip, inn, gain):
        super().__init__(name, op, on, ip, inn)
        self.gain = float(gain)

    def stamp_A(self, A, ctx):
        op, on, ip, inn = self.idx
        k = self.br[0]
        _stamp_vsrc_kcl(A, k, op, on)
        if ip >= 0:
            A[k, ip] -= self.gain
        if inn >= 0:
            A[k, inn] += self.gain

    def current(self, x):
        return x[self.br[0]]


class VCCS(Element):
    """G: current gm * V(i+, i-) flows from o+ through the source to o-."""

    def __init__(self, name, op, on, ip, inn, gm):
        super().__init__(name, op, on, ip, inn)
        self.gm = float(gm)
        self._i = 0.0

    def stamp_A(self, A, ctx):
        op, on, ip, inn = self.idx
        for row, sr in ((op, 1.0), (on, -1.0)):
            if row < 0:
                continue
            if ip >= 0:
                A[row, ip] += sr * self.gm
            if inn >= 0:
                A[row, inn] -= sr * self.gm

    def update(self, x, ctx):
        _, _, ip, inn = self.idx
        self._i = self.gm * (_v(x, ip) - _v(x, inn))

    def current(self, x):
        return self._i


class CCCS(Element):
    """F: current gain * I(ctrl) flows from o+ through the source to o-.
    ``ctrl`` names an element with a branch current (voltage source,
    inductor, E/H source...)."""

    def __init__(self, name, op, on, ctrl, gain):
        super().__init__(name, op, on)
        self.ctrl, self.gain = ctrl, float(gain)
        self._i = 0.0

    def resolve(self, lookup):
        el = lookup(self.ctrl)
        if not el.br:
            raise ValueError(f"{self.name}: controlling element {self.ctrl!r} has no branch current")
        self.kc = el.br[0]

    def stamp_A(self, A, ctx):
        op, on = self.idx
        if op >= 0:
            A[op, self.kc] += self.gain
        if on >= 0:
            A[on, self.kc] -= self.gain

    def update(self, x, ctx):
        self._i = self.gain * x[self.kc]

    def current(self, x):
        return self._i


class CCVS(Element):
    """H: V(o+, o-) = r * I(ctrl)."""
    n_branch = 1

    def __init__(self, name, op, on, ctrl, r):
        super().__init__(name, op, on)
        self.ctrl, self.r = ctrl, float(r)

    def resolve(self, lookup):
        el = lookup(self.ctrl)
        if not el.br:
            raise ValueError(f"{self.name}: controlling element {self.ctrl!r} has no branch current")
        self.kc = el.br[0]

    def stamp_A(self, A, ctx):
        op, on = self.idx
        k = self.br[0]
        _stamp_vsrc_kcl(A, k, op, on)
        A[k, self.kc] -= self.r

    def current(self, x):
        return x[self.br[0]]


class _SaturatingVCVS(Element):
    """V(o+, o-) = sat(gain * V(i+, i-)) with smooth (tanh) rail limiting."""
    n_branch = 1
    is_nonlinear = True

    def __init__(self, name, op, on, ip, inn, gain, vmin, vmax):
        super().__init__(name, op, on, ip, inn)
        self.gain, self.vmin, self.vmax = float(gain), float(vmin), float(vmax)
        self.m = 0.05 * (self.vmax - self.vmin)
        self.limited = False

    def _sat(self, y):
        hi, lo, m = self.vmax - self.m, self.vmin + self.m, self.m
        if y > hi:
            t = math.tanh((y - hi) / m)
            return hi + m * t, 1 - t * t
        if y < lo:
            t = math.tanh((y - lo) / m)
            return lo + m * t, 1 - t * t
        return y, 1.0

    def stamp_A(self, A, ctx):
        op, on, _, _ = self.idx
        _stamp_vsrc_kcl(A, self.br[0], op, on)

    def init(self, ctx):
        self.y_it = 0.0

    def stamp_nl(self, A, rhs, x, ctx):
        _, _, ip, inn = self.idx
        k = self.br[0]
        u = _v(x, ip) - _v(x, inn)
        # limit the change of the internal (pre-saturation) output between
        # Newton iterations so the iteration cannot jump across the knee;
        # deep in saturation the exact value no longer matters
        span = self.vmax - self.vmin
        y = min(self.vmax + span, max(self.vmin - span, self.gain * u))
        step = 0.5 * span
        y_lim = self.y_it + max(-step, min(step, y - self.y_it))
        self.limited = abs(y_lim - y) > 1e-12 * span
        self.y_it = y_lim
        u = y_lim / self.gain
        f, df = self._sat(y_lim)
        fp = self.gain * df
        if ip >= 0:
            A[k, ip] -= fp
        if inn >= 0:
            A[k, inn] += fp
        rhs[k] += f - fp * u

    def current(self, x):
        return x[self.br[0]]


class OpAmp(Element):
    """Operational amplifier (output referred to ground).

    gain : open-loop DC gain
    gbw  : gain-bandwidth product in Hz (None = infinite bandwidth)
    vmax, vmin : output rails (None = no saturation)
    rout : output resistance
    en, i_n : input voltage noise (V/sqrt(Hz)) and input current noise (A/sqrt(Hz), at each input) for ``noise`` analyses, flat above the flicker corners
    fce, fci : 1/f corner frequencies (Hz) of the voltage and current noise (0 = white only); the density is ``en sqrt(1 + fce / f)``
    """

    def __init__(self, name, inp, inn, out, gain=1e5, gbw=None, vmax=None, vmin=None, rout=0.0, en=0.0, i_n=0.0, fce=0.0, fci=0.0):
        super().__init__(name, inp, inn, out)
        self.gain, self.gbw, self.rout = float(gain), gbw, float(rout)
        self.en, self.i_n, self.fce, self.fci = float(en), float(i_n), float(fce), float(fci)
        self.vmax, self.vmin = vmax, vmin
        if (vmax is None) != (vmin is None):
            raise ValueError(f"{name}: give both vmax and vmin, or neither")

    def expand(self):
        inp, inn, out = self.nodes
        n = self.name
        prims = []
        drv = out if not self.rout else f"{n}#o"
        if self.gbw:
            x = f"{n}#p"
            gm = 1e-3
            r = self.gain / gm
            c = gm / (2 * math.pi * float(self.gbw))
            prims += [VCCS(f"{n}_gm", "0", x, inp, inn, gm), Resistor(f"{n}_rp", x, "0", r),
                      Capacitor(f"{n}_cp", x, "0", c)]
            src_p, src_n, g = x, "0", 1.0
        else:
            src_p, src_n, g = inp, inn, self.gain
        if self.vmax is not None:
            prims.append(_SaturatingVCVS(n, drv, "0", src_p, src_n, g, self.vmin, self.vmax))
        else:
            prims.append(VCVS(n, drv, "0", src_p, src_n, g))
        if self.en or self.i_n:                                   # the noise sources enter at the first gain stage; noise_analysis reads this attribute
            stage = prims[0] if self.gbw else prims[-1]
            stage.noise_source = {"owner": n, "en": self.en, "fce": self.fce, "i_n": self.i_n, "fci": self.fci, "inp": inp, "inn": inn}
        if self.rout:
            prims.append(Resistor(f"{n}_ro", drv, out, self.rout))
        return prims


# ---------------------------------------------------------------------------
# Magnetics: saturable inductor
# ---------------------------------------------------------------------------
class SaturableInductor(Element):
    """Inductor whose inductance falls as the current approaches saturation.

    Flux linkage  lambda(i) = lsat*i + (l0 - lsat)*isat*tanh(i/isat), so the
    small-signal inductance is L(i) = lsat + (l0 - lsat)*sech^2(i/isat): ``l0``
    near zero current, falling smoothly towards ``lsat`` well above ``isat``.
    The terminal voltage is v = d(lambda)/dt, integrated with the same
    trapezoidal / backward-Euler rules as a linear inductor, so flux is
    conserved exactly.

    Probes: I(name), L(name) (present inductance), flux(name) (Wb-turns).
    """
    n_branch = 1
    is_nonlinear = True

    def __init__(self, name, a, b, l0, isat, lsat=None, ic=0.0):
        super().__init__(name, a, b)
        self.l0, self.isat, self.ic = float(l0), float(isat), float(ic)
        self.lsat = 0.1 * self.l0 if lsat is None else float(lsat)
        if not (self.l0 > 0 and self.isat > 0):
            raise ValueError(f"{name}: l0 and isat must be > 0")
        if not (0 < self.lsat <= self.l0):
            raise ValueError(f"{name}: lsat must satisfy 0 < lsat <= l0")
        self.limited = False

    def flux(self, i):
        return self.lsat * i + (self.l0 - self.lsat) * self.isat * math.tanh(i / self.isat)

    def inductance(self, i):
        t = math.tanh(i / self.isat)
        return self.lsat + (self.l0 - self.lsat) * (1.0 - t * t)

    def init(self, ctx):
        self.i_prev, self.v_prev = self.ic, 0.0
        self.lam_prev = self.flux(self.ic)
        self._i = self.ic

    def stamp_A(self, A, ctx):
        a, b = self.idx
        k = self.br[0]
        if a >= 0:
            A[a, k] += 1
            A[k, a] += 1
        if b >= 0:
            A[b, k] -= 1
            A[k, b] -= 1

    def stamp_nl(self, A, rhs, x, ctx):
        if ctx.method == "dc":                 # v = 0: the inductor is a short circuit
            return
        k = self.br[0]
        f = (2.0 if ctx.method == "trap" else 1.0) / ctx.dt
        i0 = x[k]
        ld, lam0 = self.inductance(i0), self.flux(i0)
        # v = f*(lambda(i) - lambda_prev) - [v_prev], linearised about i0
        A[k, k] -= f * ld
        rhs[k] += -f * self.lam_prev - (self.v_prev if ctx.method == "trap" else 0.0) + f * (lam0 - ld * i0)

    def stamp_ac(self, Y, rhs, w, ctx):
        self.stamp_A(Y, ctx)
        Y[self.br[0], self.br[0]] -= 1j * w * self.inductance(ctx.x[self.br[0]])

    def update(self, x, ctx):
        i = x[self.br[0]]
        self._i, self.i_prev = i, i
        self.v_prev = self.voltage(x)
        self.lam_prev = self.flux(i)

    def current(self, x):
        return self._i

    def probes(self, x):
        return {f"I({self.name})": self._i, f"L({self.name})": self.inductance(self._i),
                f"flux({self.name})": self.lam_prev}


# ---------------------------------------------------------------------------
# Photovoltaic panel
# ---------------------------------------------------------------------------
class SolarPanel(Element):
    """Photovoltaic panel or array: the single-diode model of ``openpe.pv`` solved inside the circuit (Newton companion).

        SolarPanel("PV1", "+", "-", voc=37.8, isc=8.9, vmp=30.5, imp=8.2, cells=60, series=10, parallel=2, g=1000, t=25)

    The panel delivers current out of its ``+`` node.  ``g`` is the irradiance in W/m2 and ``t`` the cell temperature in
    degC (or, with ``noct`` given, the ambient temperature: cell = ambient + (noct - 20) * g / 800).  Each is a number,
    a function f(t) of time, or the name of a control signal, so shading, clouds and temperature can be driven from
    a waveform, a lookup table or a block diagram.  ``series`` x ``parallel`` modules make the array.
    Probes: I(P) (current into the circuit), power(P) (W), irr(P), tcell(P).
    """
    is_nonlinear = True

    def __init__(self, name, a, b, voc=37.8, isc=8.9, vmp=30.5, imp=8.2, cells=60, series=1, parallel=1, ki=0.0005,
                 n=None, kv=None, g=1000.0, t=25.0, noct=None, module=None):
        super().__init__(name, a, b)
        from ..energy.pv import PVModule
        base = module or PVModule.from_datasheet(float(voc), float(isc), float(vmp), float(imp), cells=int(cells), ki=float(ki),
                                                 n=n, kv=kv)
        self.module = base.scaled(series, parallel) if (series != 1 or parallel != 1) else base
        self.g_spec, self.t_spec = g, t
        self.noct = None if noct is None else float(noct)
        self.series, self.parallel = int(series), int(parallel)

    def _val(self, spec, ctx, default_t=0.0):
        if isinstance(spec, str):
            return float(ctx.signals.get(spec, 0.0))
        if callable(spec):
            return float(spec(ctx.t))
        return float(spec)

    def _condition(self, ctx):
        g = max(self._val(self.g_spec, ctx), 0.0)
        t = self._val(self.t_spec, ctx)
        if self.noct is not None:
            t = t + (self.noct - 20.0) * g / 800.0
        return g, t

    def init(self, ctx):
        self.g, self.t_cell = self._condition(ctx)
        self.v_it = 0.0
        self.i_out = 0.0
        self.v_out = 0.0

    def stamp_b(self, rhs, ctx):
        self.g, self.t_cell = self._condition(ctx)

    def stamp_nl(self, A, rhs, x, ctx):
        m = self.module
        voc = m.voc_at(max(self.g, 1.0), self.t_cell)
        v = self.voltage(x)
        # the exponential grows quickly past Voc: keep the linearisation point inside the useful range and limit each Newton step
        v = min(max(v, -2.0 * voc), 1.25 * voc)
        dv = v - self.v_it
        step = 0.15 * voc + 1.0
        if abs(dv) > step:
            v = self.v_it + math.copysign(step, dv)
        self.v_it = v
        g = max(self.g, 1e-3)
        i = m.current(v, g, self.t_cell)
        gd = -m.didv(v, i, g, self.t_cell)
        a, b = self.idx
        stamp_g(A, a, b, gd + GMIN)
        stamp_i(rhs, a, b, -i - (gd + GMIN) * v)

    def update(self, x, ctx):
        v = self.voltage(x)
        self.v_out = v
        self.i_out = self.module.current(v, max(self.g, 1e-3), self.t_cell) if self.g > 0 else 0.0
        self.v_it = v

    def current(self, x):
        return -self.i_out

    def probes(self, x):
        return {f"I({self.name})": -self.i_out, f"power({self.name})": self.v_out * self.i_out,
                f"irr({self.name})": self.g, f"tcell({self.name})": self.t_cell}
