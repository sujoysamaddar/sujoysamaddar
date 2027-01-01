"""Power-circuit elements.

All elements are stamped into a Modified Nodal Analysis (MNA) system using
companion models (trapezoidal or backward-Euler).  Switching devices are
piecewise-linear (on = small resistance, off = large resistance), which is
what makes fixed-step simulation of switching converters fast: every distinct
combination of switch states gives one matrix, and each matrix is factorised
only once and then cached.

Sign convention: an element's current is the current flowing from its first
node to its second node *through the element* (passive sign convention), so
v*i > 0 means power absorbed.  For sources this means delivered power is
negative.
"""
import math

import numpy as np

from .batterymodel import cell_ocv
from .waveforms import as_waveform

GROUND_NAMES = {"0", "gnd", "GND", "ground"}


def stamp_g(A, a, b, g):
    """Conductance g between matrix indices a and b (-1 = ground)."""
    if a >= 0:
        A[a, a] += g
    if b >= 0:
        A[b, b] += g
    if a >= 0 and b >= 0:
        A[a, b] -= g
        A[b, a] -= g


def stamp_i(rhs, a, b, i):
    """Ideal current source of value i flowing from node a to node b
    through the source (i.e. injected into node b)."""
    if a >= 0:
        rhs[a] -= i
    if b >= 0:
        rhs[b] += i


def _v(x, k):
    return x[k] if k >= 0 else 0.0


class Element:
    """Base class for power-circuit elements."""

    n_branch = 0          # extra MNA unknowns (branch currents, speeds, ...)
    is_switching = False  # True for devices with on/off state
    is_nonlinear = False  # True for devices linearised by Newton-Raphson

    def __init__(self, name, *nodes):
        self.name = name
        self.nodes = [str(n) for n in nodes]
        self.idx = []
        self.br = []

    # -- hooks -----------------------------------------------------------
    def expand(self):
        """Return primitive elements this element is made of (default: itself)."""
        return [self]

    def init(self, ctx):
        pass

    def stamp_A(self, A, ctx):
        pass

    def stamp_b(self, rhs, ctx):
        pass

    def update(self, x, ctx):
        """Called once a time step has been accepted."""

    def resolve(self, lookup):
        """Called after MNA indices are assigned; ``lookup(name)`` returns
        another primitive element (used by current-controlled sources)."""

    def stamp_nl(self, A, rhs, x, ctx):
        """Nonlinear devices: stamp the Newton-Raphson linearisation about x."""

    def stamp_ac(self, Y, rhs, w, ctx):
        """Small-signal AC stamp at angular frequency w about the operating
        point ctx.x (ctx.method == 'dc').  Default: frequency-independent
        stamp plus, for nonlinear devices, their small-signal conductances."""
        self.stamp_A(Y, ctx)
        if self.is_nonlinear:
            self.stamp_nl(Y, np.zeros(Y.shape[0]), ctx.x, ctx)

    def current(self, x):
        return 0.0

    def voltage(self, x):
        return _v(x, self.idx[0]) - _v(x, self.idx[1])

    def probes(self, x):
        return {f"I({self.name})": self.current(x)}

    def __repr__(self):
        return f"{type(self).__name__}({self.name!r}, {', '.join(self.nodes)})"


# ---------------------------------------------------------------------------
# Passive elements
# ---------------------------------------------------------------------------
class Resistor(Element):
    tc1 = 0.0                   # temperature coefficients (1/K, 1/K^2) used by Circuit.set_temperature
    tc2 = 0.0

    def __init__(self, name, a, b, r, tc1=0.0, tc2=0.0):
        super().__init__(name, a, b)
        self.r = float(r)
        self.tc1, self.tc2 = float(tc1), float(tc2)
        if self.r <= 0:
            raise ValueError(f"{name}: resistance must be > 0")

    def stamp_A(self, A, ctx):
        stamp_g(A, self.idx[0], self.idx[1], 1.0 / self.r)

    def current(self, x):
        return self.voltage(x) / self.r


class Capacitor(Element):
    def __init__(self, name, a, b, c, ic=0.0):
        super().__init__(name, a, b)
        self.c, self.ic = float(c), float(ic)

    def init(self, ctx):
        self.v_prev, self.i_prev = self.ic, 0.0

    def _geq(self, ctx):
        if ctx.method == "dc":
            return 0.0  # open circuit
        return (2.0 if ctx.method == "trap" else 1.0) * self.c / ctx.dt

    def _ieq(self, ctx):
        g = self._geq(ctx)
        return g * self.v_prev + (self.i_prev if ctx.method == "trap" else 0.0)

    def stamp_ac(self, Y, rhs, w, ctx):
        stamp_g(Y, self.idx[0], self.idx[1], 1j * w * self.c)

    def stamp_A(self, A, ctx):
        stamp_g(A, self.idx[0], self.idx[1], self._geq(ctx))

    def stamp_b(self, rhs, ctx):
        stamp_i(rhs, self.idx[1], self.idx[0], self._ieq(ctx))

    def update(self, x, ctx):
        v = self.voltage(x)
        self.i_prev = self._geq(ctx) * v - self._ieq(ctx)
        self.v_prev = v

    def current(self, x):
        return self.i_prev  # valid after update()


class Inductor(Element):
    """Inductor with its current as an MNA unknown (exact short circuit in
    DC analysis; usable as the controlling branch of F/H sources)."""
    n_branch = 1

    def __init__(self, name, a, b, l, ic=0.0):
        super().__init__(name, a, b)
        self.l, self.ic = float(l), float(ic)

    def init(self, ctx):
        self.v_prev, self.i_prev = 0.0, self.ic

    def _req(self, ctx):
        if ctx.method == "dc":
            return 0.0
        return (2.0 if ctx.method == "trap" else 1.0) * self.l / ctx.dt

    def stamp_A(self, A, ctx):
        a, b = self.idx
        k = self.br[0]
        if a >= 0:
            A[a, k] += 1
            A[k, a] += 1
        if b >= 0:
            A[b, k] -= 1
            A[k, b] -= 1
        A[k, k] -= self._req(ctx)

    def stamp_b(self, rhs, ctx):
        # trap: v_n - (2L/dt) i_n = -v_{n-1} - (2L/dt) i_{n-1}
        # be:   v_n - (L/dt)  i_n = -(L/dt) i_{n-1}
        r = self._req(ctx)
        rhs[self.br[0]] += -r * self.i_prev - (self.v_prev if ctx.method == "trap" else 0.0)

    def stamp_ac(self, Y, rhs, w, ctx):
        self.stamp_A(Y, ctx)
        Y[self.br[0], self.br[0]] -= 1j * w * self.l

    def update(self, x, ctx):
        self.i_prev = x[self.br[0]]
        self.v_prev = self.voltage(x)

    def current(self, x):
        return self.i_prev


class CoupledInductors(Element):
    """Two magnetically coupled inductors (L1: a-b, L2: c-d, coupling k).

    Modelled with two branch currents as unknowns:
        v1 = L1 di1/dt + M di2/dt,   v2 = M di1/dt + L2 di2/dt
    """
    n_branch = 2

    def __init__(self, name, a, b, c, d, l1, l2, k=0.99):
        super().__init__(name, a, b, c, d)
        self.l1, self.l2, self.k = float(l1), float(l2), float(k)
        self.m = self.k * (self.l1 * self.l2) ** 0.5

    def init(self, ctx):
        self.i1 = self.i2 = 0.0
        self.v1 = self.v2 = 0.0

    def stamp_A(self, A, ctx):
        a, b, c, d = self.idx
        k1, k2 = self.br
        f = self._f(ctx)
        for n, s in ((a, 1), (b, -1)):
            if n >= 0:
                A[n, k1] += s
                A[k1, n] += s
        for n, s in ((c, 1), (d, -1)):
            if n >= 0:
                A[n, k2] += s
                A[k2, n] += s
        A[k1, k1] -= f * self.l1
        A[k1, k2] -= f * self.m
        A[k2, k1] -= f * self.m
        A[k2, k2] -= f * self.l2

    @staticmethod
    def _f(ctx):
        if ctx.method == "dc":
            return 0.0
        return (2.0 if ctx.method == "trap" else 1.0) / ctx.dt

    def stamp_ac(self, Y, rhs, w, ctx):
        self.stamp_A(Y, ctx)
        k1, k2 = self.br
        Y[k1, k1] -= 1j * w * self.l1
        Y[k1, k2] -= 1j * w * self.m
        Y[k2, k1] -= 1j * w * self.m
        Y[k2, k2] -= 1j * w * self.l2

    def stamp_b(self, rhs, ctx):
        k1, k2 = self.br
        f = self._f(ctx)
        r1 = -f * (self.l1 * self.i1 + self.m * self.i2)
        r2 = -f * (self.m * self.i1 + self.l2 * self.i2)
        if ctx.method == "trap":
            r1 -= self.v1
            r2 -= self.v2
        rhs[k1] += r1
        rhs[k2] += r2

    def update(self, x, ctx):
        a, b, c, d = self.idx
        self.i1, self.i2 = x[self.br[0]], x[self.br[1]]
        self.v1 = _v(x, a) - _v(x, b)
        self.v2 = _v(x, c) - _v(x, d)

    def current(self, x):
        return self.i1

    def probes(self, x):
        return {f"I1({self.name})": self.i1, f"I2({self.name})": self.i2}


# ---------------------------------------------------------------------------
# Sources
# ---------------------------------------------------------------------------
class VoltageSource(Element):
    """Independent or signal-controlled voltage source (+ node a, - node b).

    value  : number, Waveform or f(t)
    signal : name of a control signal; if given, V = gain * signal
             (PSIM-style link from the control circuit to the power circuit)
    """
    n_branch = 1

    def __init__(self, name, a, b, value=0.0, signal=None, gain=1.0, ac=0.0, ac_phase=0.0, dc=None):
        super().__init__(name, a, b)
        self.wave = as_waveform(value)
        self.signal, self.gain = signal, float(gain)
        self.ac, self.ac_phase = float(ac), float(ac_phase)
        self.dc = None if dc is None else float(dc)   # value used by DC analyses (SPICE 'DC')

    def value(self, ctx):
        if ctx.method == "dc" and self.dc is not None:
            return self.dc * ctx.source_scale
        if self.signal is not None:
            return self.gain * ctx.signals[self.signal] * ctx.source_scale
        return self.wave(ctx.t) * ctx.source_scale

    def phasor(self):
        """AC small-signal excitation (magnitude ac, phase ac_phase deg)."""
        return self.ac * np.exp(1j * np.radians(self.ac_phase))

    def stamp_A(self, A, ctx):
        a, b = self.idx
        k = self.br[0]
        if a >= 0:
            A[a, k] += 1
            A[k, a] += 1
        if b >= 0:
            A[b, k] -= 1
            A[k, b] -= 1

    def stamp_b(self, rhs, ctx):
        rhs[self.br[0]] += self.value(ctx)

    def stamp_ac(self, Y, rhs, w, ctx):
        self.stamp_A(Y, ctx)
        rhs[self.br[0]] += self.phasor()

    def current(self, x):
        return x[self.br[0]]


class CurrentSource(Element):
    """Independent or signal-controlled current source; current flows from a
    to b through the source (out of node b into the external circuit)."""

    def __init__(self, name, a, b, value=0.0, signal=None, gain=1.0, ac=0.0, ac_phase=0.0, dc=None):
        super().__init__(name, a, b)
        self.wave = as_waveform(value)
        self.signal, self.gain = signal, float(gain)
        self.ac, self.ac_phase = float(ac), float(ac_phase)
        self.dc = None if dc is None else float(dc)   # value used by DC analyses (SPICE 'DC')
        self._i = 0.0

    def value(self, ctx):
        if ctx.method == "dc" and self.dc is not None:
            return self.dc * ctx.source_scale
        if self.signal is not None:
            return self.gain * ctx.signals[self.signal] * ctx.source_scale
        return self.wave(ctx.t) * ctx.source_scale

    def phasor(self):
        """AC small-signal excitation (magnitude ac, phase ac_phase deg)."""
        return self.ac * np.exp(1j * np.radians(self.ac_phase))

    def stamp_b(self, rhs, ctx):
        self._i = self.value(ctx)
        stamp_i(rhs, self.idx[0], self.idx[1], self._i)

    def stamp_ac(self, Y, rhs, w, ctx):
        stamp_i(rhs, self.idx[0], self.idx[1], self.phasor())

    def current(self, x):
        return self._i


class ThreePhaseSource(Element):
    """Balanced 3-phase Y-connected sine source: phases a, b, c and neutral n.
    vll_rms is the line-to-line RMS voltage."""

    def __init__(self, name, a, b, c, n, vll_rms, freq, phase=0.0):
        super().__init__(name, a, b, c, n)
        self.vll_rms, self.freq, self.phase = float(vll_rms), float(freq), float(phase)

    def expand(self):
        from .waveforms import Sine
        amp = self.vll_rms * (2.0 / 3.0) ** 0.5
        n = self.nodes[3]
        return [VoltageSource(f"{self.name}_{p}", node, n, Sine(amp, self.freq, self.phase + sh))
                for p, node, sh in zip("abc", self.nodes[:3], (0, -120, 120))]


# ---------------------------------------------------------------------------
# Switching devices
# ---------------------------------------------------------------------------
class _Switching(Element):
    """Piecewise-linear switching device with optional loss parameters.

    Conduction loss comes from ron and the on-state drop vf.  Switching loss
    is modelled the way data sheets give it: eon / eoff are the energies
    (joules) dissipated at turn-on / turn-off measured at the reference
    blocking voltage ``vref`` and current ``iref``, and scale linearly with
    the actual voltage and current at each commutation:

        E_on  = eon  * (V_blocking / vref) * (I_after_turn_on  / iref)
        E_off = eoff * (V_blocking / vref) * (I_before_turn_off / iref)

    The running total is recorded as the probe ``Esw(<name>)`` (joules).
    """
    is_switching = True

    def __init__(self, name, a, b, ron=1e-3, roff=1e6, vf=0.0, eon=0.0, eoff=0.0, vref=1.0, iref=1.0):
        super().__init__(name, a, b)
        self.ron, self.roff, self.vf = float(ron), float(roff), float(vf)
        self.eon, self.eoff = float(eon), float(eoff)
        self.vref, self.iref = float(vref), float(iref)
        if self.vref <= 0 or self.iref <= 0:
            raise ValueError(f"{name}: vref and iref must be > 0")
        self.on = False
        self._i = 0.0
        self.esw = 0.0               # accumulated switching energy (J)
        self._was_on, self._v_prev, self._i_prev = False, 0.0, 0.0

    def stamp_A(self, A, ctx):
        stamp_g(A, self.idx[0], self.idx[1], 1.0 / (self.ron if self.on else self.roff))

    def stamp_b(self, rhs, ctx):
        if self.on and self.vf:
            stamp_i(rhs, self.idx[1], self.idx[0], self.vf / self.ron)

    def _current(self, x):
        v = self.voltage(x)
        if self.on:
            return (v - self.vf) / self.ron
        return v / self.roff

    def set_gate(self, ctx):
        """Update state from control signals at the start of a step."""

    def violation(self, x, ctx):
        """How strongly (in volts) solution x contradicts the present state;
        0 if consistent.  Self-commutated devices override this."""
        return 0.0

    def check(self, x, ctx):
        """Flip state if inconsistent with solution x; return True if flipped."""
        if self.violation(x, ctx) > 0.0:
            self.on = not self.on
            return True
        return False

    def init(self, ctx):
        self.esw = 0.0
        self._was_on, self._v_prev, self._i_prev = False, 0.0, 0.0

    def update(self, x, ctx):
        v, i = self.voltage(x), self._current(x)
        if self.on != self._was_on and (self.eon or self.eoff):
            if self.on:          # turn-on: blocking voltage before, current after
                self.esw += self.eon * abs(self._v_prev) / self.vref * abs(i) / self.iref
            else:                # turn-off: current before, blocking voltage after
                self.esw += self.eoff * abs(v) / self.vref * abs(self._i_prev) / self.iref
        self._was_on, self._v_prev, self._i_prev, self._i = self.on, v, i, i

    def current(self, x):
        return self._i

    def probes(self, x):
        p = {f"I({self.name})": self._i}
        if self.eon or self.eoff:
            p[f"Esw({self.name})"] = self.esw
        return p


class Diode(_Switching):
    """Ideal diode, anode a, cathode b, with optional forward drop vf.

    erec: reverse-recovery energy (J) at vref / iref, dissipated when the
    diode turns off (see _Switching)."""

    def __init__(self, name, a, b, ron=1e-3, roff=1e6, vf=0.0, erec=0.0, vref=1.0, iref=1.0, eon=0.0):
        super().__init__(name, a, b, ron, roff, vf, eon=eon, eoff=erec, vref=vref, iref=iref)

    def violation(self, x, ctx):
        if self.on:
            return max(0.0, -self._current(x) * self.ron - 1e-12)
        return max(0.0, self.voltage(x) - self.vf - 1e-9)


class Switch(_Switching):
    """Gate-controlled ideal switch (MOSFET/IGBT/GTO style).

    gate        : control signal name; device is on while signal > 0.5
    body_diode  : add an anti-parallel diode (b -> a), as in a MOSFET or an
                  IGBT module
    coss, coss_vj, coss_m : output capacitance ``coss / (1 - v/coss_vj)^coss_m`` across the switch (see ``VarCap``), the
                  nonlinear drain-source capacitance of a power MOSFET (0 = none)
    tail, tail_tau : IGBT turn-off tail: after the gate turns it off, a current of
                  ``tail`` x (current just before turn-off) keeps flowing from a to b and decays
                  with time constant ``tail_tau`` (a few hundred nanoseconds to microseconds).
                  It flows against the blocking voltage, so it adds turn-off loss
                  (about Vdc x tail x Ioff x tail_tau) without changing the matrices.
    """

    def __init__(self, name, a, b, gate, ron=1e-3, roff=1e6, body_diode=False, vf_diode=0.0,
                 vf=0.0, eon=0.0, eoff=0.0, vref=1.0, iref=1.0, erec=0.0, tail=0.0, tail_tau=1e-6, coss=0.0, coss_vj=3.0, coss_m=0.5):
        super().__init__(name, a, b, ron, roff, vf, eon=eon, eoff=eoff, vref=vref, iref=iref)
        self.coss, self.coss_vj, self.coss_m = float(coss), float(coss_vj), float(coss_m)   # output capacitance at zero volts: a VarCap a-b
        self.tail, self.tail_tau = float(tail), float(tail_tau)
        if self.tail < 0 or self.tail_tau <= 0:
            raise ValueError(f"{name}: tail must be >= 0 and tail_tau > 0")
        self._t_off, self._i_off, self._i_tail = None, 0.0, 0.0
        self.gate = gate
        self.body_diode = body_diode
        self.vf_diode = vf_diode
        self.erec = float(erec)         # reverse-recovery energy of the body diode

    def expand(self):
        out = [self]
        if self.coss:
            from .devices import VarCap
            out.append(VarCap(f"{self.name}_coss", self.nodes[0], self.nodes[1], self.coss, self.coss_vj, self.coss_m))
        if self.body_diode:
            out.append(Diode(f"{self.name}_D", self.nodes[1], self.nodes[0],
                             ron=self.ron, roff=self.roff, vf=self.vf_diode, erec=self.erec,
                             vref=self.vref, iref=self.iref))
        return out

    def stamp_b(self, rhs, ctx):
        super().stamp_b(rhs, ctx)
        self._i_tail = 0.0
        if self.tail and not self.on and self._t_off is not None:
            i_t = self.tail * self._i_off * math.exp(-(ctx.t - self._t_off) / self.tail_tau)
            if abs(i_t) > 1e-12 * max(abs(self._i_off), 1e-30):
                self._i_tail = i_t
                stamp_i(rhs, self.idx[0], self.idx[1], i_t)

    def _current(self, x):
        return super()._current(x) + (self._i_tail if not self.on else 0.0)

    def update(self, x, ctx):
        if self.tail and self._was_on and not self.on:                      # turned off in this step: remember the current that was flowing
            self._t_off, self._i_off = ctx.t - ctx.dt, max(self._i_prev, 0.0)
        elif self.on:
            self._t_off = None
        super().update(x, ctx)

    def set_gate(self, ctx):
        self.on = ctx.signals[self.gate] > 0.5


class Thyristor(_Switching):
    """SCR: turns on when gated with positive anode-cathode voltage, stays on
    until its current falls to zero."""

    def __init__(self, name, a, b, gate, ron=1e-3, roff=1e6, vf=0.0, eon=0.0, eoff=0.0, vref=1.0, iref=1.0):
        super().__init__(name, a, b, ron, roff, vf, eon=eon, eoff=eoff, vref=vref, iref=iref)
        self.gate = gate
        self._g = False

    def set_gate(self, ctx):
        self._g = ctx.signals[self.gate] > 0.5

    def violation(self, x, ctx):
        if self.on:
            return max(0.0, -self._current(x) * self.ron - 1e-12)
        if self._g:
            return max(0.0, self.voltage(x) - self.vf - 1e-9)
        return 0.0


# ---------------------------------------------------------------------------
# Magnetics
# ---------------------------------------------------------------------------
class IdealTransformer(Element):
    """Ideal 2-winding transformer, primary p1-p2, secondary s1-s2,
    n = Np/Ns.  Dot on p1 and s1."""
    n_branch = 1

    def __init__(self, name, p1, p2, s1, s2, n):
        super().__init__(name, p1, p2, s1, s2)
        self.n = float(n)

    def stamp_A(self, A, ctx):
        p1, p2, s1, s2 = self.idx
        k = self.br[0]
        for node, coef in ((p1, 1.0), (p2, -1.0), (s1, -self.n), (s2, self.n)):
            if node >= 0:
                A[node, k] += coef
                A[k, node] += coef

    def current(self, x):
        return x[self.br[0]]

    def probes(self, x):
        return {f"I({self.name})": x[self.br[0]], f"Is({self.name})": -self.n * x[self.br[0]]}


class Transformer(Element):
    """Practical transformer: ideal transformer + optional magnetising
    inductance (lm, on primary) and leakage inductances / winding resistances.

    ``isat`` (A, magnetising current at the knee) makes the magnetising inductance saturate, with ``lsat`` the inductance deep in saturation (default ``0.1 lm``): that is what
    produces transformer inrush current and the peaky no-load current of an overexcited core.  ``rc`` (ohm, referred to the primary) in parallel with it stands for the core loss.
    """

    def __init__(self, name, p1, p2, s1, s2, n, lm=None, llk=None, rp=None, rs=None, isat=None, lsat=None, rc=None):
        super().__init__(name, p1, p2, s1, s2)
        self.n, self.lm, self.llk, self.rp, self.rs = n, lm, llk, rp, rs
        self.isat, self.lsat, self.rc = isat, lsat, rc
        if (isat or rc) and not lm:
            raise ValueError(f"{name}: isat and rc describe the magnetising branch: give lm as well")

    def expand(self):
        p1, p2, s1, s2 = self.nodes
        out = []
        pin = p1
        if self.rp:
            out.append(Resistor(f"{self.name}_Rp", pin, f"{self.name}_np1", self.rp))
            pin = f"{self.name}_np1"
        if self.llk:
            out.append(Inductor(f"{self.name}_Llk", pin, f"{self.name}_np2", self.llk))
            pin = f"{self.name}_np2"
        sin_ = s1
        if self.rs:
            out.append(Resistor(f"{self.name}_Rs", f"{self.name}_ns", s1, self.rs))
            sin_ = f"{self.name}_ns"
        if self.lm:
            if self.isat:
                from .devices import SaturableInductor
                out.append(SaturableInductor(f"{self.name}_Lm", pin, p2, self.lm, self.isat, lsat=self.lsat))
            else:
                out.append(Inductor(f"{self.name}_Lm", pin, p2, self.lm))
            if self.rc:
                out.append(Resistor(f"{self.name}_Rc", pin, p2, self.rc))
        out.append(IdealTransformer(self.name, pin, p2, sin_, s2, self.n))
        return out


class MultiWindingTransformer(Element):
    """Transformer with one primary and any number of secondaries (centre-tapped rectifier, push-pull, flyback with a bias winding, isolated multi-output supply).

    ``windings`` is a list of ``(a, b, n)`` or ``(a, b, n, rs, llk)``: the secondary nodes with the turns ratio ``n = Np / Ns`` (dot on ``a``) and optionally that winding's
    resistance and leakage inductance.  The magnetising branch (``lm`` with ``isat`` / ``lsat`` saturation, ``rc`` core loss) and the primary ``rp`` / ``llk`` are shared exactly as in
    :class:`Transformer`; every secondary is an ideal transformer across the primary magnetising node, so ampere-turns balance holds for any combination of loads.
    A centre-tapped secondary is two windings sharing the centre node.
    """

    def __init__(self, name, p1, p2, windings, lm=None, llk=None, rp=None, isat=None, lsat=None, rc=None):
        if not windings:
            raise ValueError(f"{name}: give at least one secondary winding")
        norm = []
        for w in windings:
            w = tuple(w)
            if len(w) not in (3, 5):
                raise ValueError(f"{name}: a winding is (a, b, n) or (a, b, n, rs, llk)")
            a, b, n = w[:3]
            if float(n) <= 0:
                raise ValueError(f"{name}: turns ratios must be > 0")
            norm.append((str(a), str(b), float(n), float(w[3]) if len(w) == 5 else 0.0, float(w[4]) if len(w) == 5 else 0.0))
        super().__init__(name, p1, p2, *[x for w in norm for x in w[:2]])
        self.windings = norm
        self.lm, self.llk, self.rp, self.isat, self.lsat, self.rc = lm, llk, rp, isat, lsat, rc
        if (isat or rc) and not lm:
            raise ValueError(f"{name}: isat and rc describe the magnetising branch: give lm as well")

    def expand(self):
        p1, p2 = self.nodes[:2]
        n = self.name
        out, pin = [], p1
        if self.rp:
            out.append(Resistor(f"{n}_Rp", pin, f"{n}_np1", self.rp))
            pin = f"{n}_np1"
        if self.llk:
            out.append(Inductor(f"{n}_Llk", pin, f"{n}_np2", self.llk))
            pin = f"{n}_np2"
        if self.lm:
            if self.isat:
                from .devices import SaturableInductor
                out.append(SaturableInductor(f"{n}_Lm", pin, p2, self.lm, self.isat, lsat=self.lsat))
            else:
                out.append(Inductor(f"{n}_Lm", pin, p2, self.lm))
            if self.rc:
                out.append(Resistor(f"{n}_Rc", pin, p2, self.rc))
        for k, (a, b, ratio, rs, llk) in enumerate(self.windings, 1):
            tip = a
            if rs:
                out.append(Resistor(f"{n}_Rs{k}", a, f"{n}_s{k}r", rs))
                tip = f"{n}_s{k}r"
            if llk:
                out.append(Inductor(f"{n}_Ls{k}", tip, f"{n}_s{k}l", llk))
                tip = f"{n}_s{k}l"
            out.append(IdealTransformer(f"{n}_W{k}", pin, p2, tip, b, ratio))
        return out


GROUPS = {"Yy0": ("Y", "y", 0), "Dd0": ("D", "d", 0), "Yd1": ("Y", "d", 1), "Yd11": ("Y", "d", 11), "Dy1": ("D", "y", 1), "Dy11": ("D", "y", 11),
          "Yy6": ("Y", "y", 6), "Dd6": ("D", "d", 6)}


class ThreePhaseTransformer(Element):
    """Three-phase transformer bank built from three single-phase :class:`Transformer` windings connected in star (``Y`` / ``y``) or delta (``D`` / ``d``) with the vector group of ``group``
    (``Yy0``, ``Dd0``, ``Yd1``, ``Yd11``, ``Dy1``, ``Dy11``, ``Yy6``, ``Dd6``): the secondary line voltages lag (clock 1) or lead (clock 11) the primary by 30 degrees, or are 180 degrees apart (clock 6).

    Nodes: primary phases ``a b c`` and secondary phases ``a2 b2 c2``; star points are ``n1`` / ``n2`` (default: internal floating nodes, give ``"0"`` to ground them).  ``n`` is the turns ratio of
    each winding (Np / Ns); ``vll1`` and ``vll2`` (rated line-to-line voltages) instead set it for the chosen connections (star divides by sqrt 3).  A delta winding without any winding
    resistance or leakage would be a loop of ideal voltage sources, so a micro-ohm secondary resistance is added unless ``rp``, ``rs`` or ``llk`` is given.  ``lm``, ``llk``, ``rp``, ``rs``, ``isat``,
    ``lsat``, ``rc`` are those of one phase winding, as in :class:`Transformer`.  Phase sequence a-b-c.
    """

    def __init__(self, name, a, b, c, a2, b2, c2, group="Yy0", n=None, vll1=None, vll2=None, n1=None, n2=None, **winding):
        super().__init__(name, a, b, c, a2, b2, c2)
        if group not in GROUPS:
            raise ValueError(f"{name}: vector group {group!r} is not supported; choose from {', '.join(GROUPS)}")
        self.group, self.winding = group, dict(winding)
        self.conn1, self.conn2, self.clock = GROUPS[group]
        if "D" in (self.conn1, self.conn2.upper()) and not ({"rp", "rs", "llk"} & set(winding)):
            self.winding["rs"] = 1e-6                    # a closed delta of ideal windings is a loop of voltage sources: a micro-ohm of winding resistance keeps it solvable
        self.n1 = n1 or f"{name}_n1"
        self.n2 = n2 or f"{name}_n2"
        if n is None:
            if not (vll1 and vll2):
                raise ValueError(f"{name}: give the winding turns ratio n, or the rated line voltages vll1 and vll2")
            n = (vll1 / (3 ** 0.5 if self.conn1 == "Y" else 1.0)) / (vll2 / (3 ** 0.5 if self.conn2 == "y" else 1.0))
        self.n = float(n)
        if self.n <= 0:
            raise ValueError(f"{name}: the turns ratio must be > 0")

    def expand(self):
        a, b, c, a2, b2, c2 = self.nodes
        p_nodes, s_nodes = [a, b, c], [a2, b2, c2]
        nm = self.name
        out = []
        # a delta winding i joins phase i to phase i+1 ("forward") or to phase i-1 ("reverse"); the voltage across it is the line voltage, which leads (forward) or lags (reverse) the phase voltage by 30 degrees.
        # The secondary winding voltage is in phase with the primary one, so the vector group is fixed by the two connections: Dy11 / Yd11 lead, Dy1 / Yd1 lag, the rest have no 30 degree term.
        fwd, rev = 1, -1
        p_dir = rev if (self.conn1 == "D" and self.clock == 1) else fwd
        s_dir = fwd if (self.conn2 == "d" and self.clock in (0, 1, 6)) else rev
        for i in range(3):
            p1, p2 = (p_nodes[i], self.n1) if self.conn1 == "Y" else (p_nodes[i], p_nodes[(i + p_dir) % 3])
            s1, s2 = (s_nodes[i], self.n2) if self.conn2 == "y" else (s_nodes[i], s_nodes[(i + s_dir) % 3])
            if self.clock == 6:                                   # reverse the secondary winding: 180 degrees
                s1, s2 = s2, s1
            out.append(Transformer(f"{nm}_{'abc'[i]}", p1, p2, s1, s2, self.n, **self.winding))
        return out


# ---------------------------------------------------------------------------
# Electrical machine (motor drive module)
# ---------------------------------------------------------------------------
class DCMotor(Element):
    """Separately-excited / PM DC machine with mechanical load.

        v = Ra*i + La di/dt + Ke*w
        J dw/dt = Kt*i - B*w - T_load

    Both electrical current i and speed w are MNA unknowns, so the
    electro-mechanical coupling is solved fully implicitly.

    t_load : number, f(t, w) or a control-signal name.
    Probes: I(M), speed(M) [rad/s], rpm(M), Te(M) [N.m].
    """
    n_branch = 2

    def __init__(self, name, a, b, ra, la, ke, j, bf=0.0, t_load=0.0, kt=None, w0=0.0):
        super().__init__(name, a, b)
        self.ra, self.la, self.ke, self.j, self.bf = map(float, (ra, la, ke, j, bf))
        self.kt = float(kt) if kt is not None else self.ke
        self.t_load = t_load
        self.w0 = float(w0)

    def init(self, ctx):
        self.i_prev, self.w_prev, self.v_prev = 0.0, self.w0, 0.0
        self.tl_prev = self._tl(ctx)

    def _tl(self, ctx):
        tl = self.t_load
        if isinstance(tl, str):
            return ctx.signals.get(tl, 0.0)
        if callable(tl):
            return float(tl(ctx.t, getattr(self, "w_prev", self.w0)))
        return float(tl)

    def stamp_A(self, A, ctx):
        a, b = self.idx
        ki, kw = self.br
        trap = ctx.method == "trap"
        if a >= 0:
            A[a, ki] += 1
            A[ki, a] += 1
        if b >= 0:
            A[b, ki] -= 1
            A[ki, b] -= 1
        if ctx.method == "dc":
            A[ki, ki] -= self.ra
            A[kw, ki] -= self.kt
            A[kw, kw] += self.bf
        elif trap:
            A[ki, ki] -= self.ra + 2 * self.la / ctx.dt
            A[kw, ki] -= self.kt / 2
            A[kw, kw] += self.j / ctx.dt + self.bf / 2
        else:
            A[ki, ki] -= self.ra + self.la / ctx.dt
            A[kw, ki] -= self.kt
            A[kw, kw] += self.j / ctx.dt + self.bf
        A[ki, kw] -= self.ke

    def stamp_b(self, rhs, ctx):
        ki, kw = self.br
        tl = self._tl(ctx)
        self._tl_now = tl
        if ctx.method == "dc":
            rhs[kw] -= tl
        elif ctx.method == "trap":
            rhs[ki] += -self.v_prev + (self.ra - 2 * self.la / ctx.dt) * self.i_prev + self.ke * self.w_prev
            rhs[kw] += self.kt / 2 * self.i_prev + (self.j / ctx.dt - self.bf / 2) * self.w_prev \
                - 0.5 * (tl + self.tl_prev)
        else:
            rhs[ki] += -self.la / ctx.dt * self.i_prev
            rhs[kw] += self.j / ctx.dt * self.w_prev - tl

    def stamp_ac(self, Y, rhs, w, ctx):
        """Small-signal model (load torque held constant)."""
        a, b = self.idx
        ki, kw = self.br
        if a >= 0:
            Y[a, ki] += 1
            Y[ki, a] += 1
        if b >= 0:
            Y[b, ki] -= 1
            Y[ki, b] -= 1
        Y[ki, ki] -= self.ra + 1j * w * self.la
        Y[ki, kw] -= self.ke
        Y[kw, ki] -= self.kt
        Y[kw, kw] += self.bf + 1j * w * self.j

    def update(self, x, ctx):
        self.i_prev = x[self.br[0]]
        self.w_prev = x[self.br[1]]
        self.v_prev = self.voltage(x)
        self.tl_prev = self._tl_now

    def current(self, x):
        return self.i_prev

    def probes(self, x):
        import math
        return {
            f"I({self.name})": self.i_prev,
            f"speed({self.name})": self.w_prev,
            f"rpm({self.name})": self.w_prev * 60 / (2 * math.pi),
            f"Te({self.name})": self.kt * self.i_prev,
        }


class Battery(Element):
    """Lithium-ion battery pack: an open-circuit voltage that follows the state of charge, behind a series
    resistance, with the SOC integrated from the current (charging current flows into the + node a).

        v(a) - v(b) = EMF(SOC) + R * i          i = current into the + terminal

    cells      series cells (EMF = cells * cell_ocv(SOC), 4.2 V per cell when full)
    capacity_ah  pack capacity (Ah);  soc0 initial state of charge 0..1
    r_int      pack resistance (ohm); default 0.8 mohm per cell for a 60 Ah cell, scaled with 1/capacity
    accel      SOC time acceleration: one simulated second moves the SOC as `accel` real seconds would, so the
               hours-long charge is visible in a millisecond-scale switching simulation
    eta        coulombic efficiency while charging
    ocv        optional f(soc) -> volts per cell replacing the built-in NMC curve
    Probes: I(B), soc(B) (0..1), ocv(B) (pack EMF, V).
    """
    n_branch = 1

    def __init__(self, name, a, b, cells=96, capacity_ah=60.0, soc0=0.2, r_int=None, accel=1.0, eta=0.99, ocv=None):
        super().__init__(name, a, b)
        self.cells, self.capacity_ah = int(cells), float(capacity_ah)
        if self.cells < 1 or self.capacity_ah <= 0:
            raise ValueError("battery needs cells >= 1 and capacity_ah > 0")
        self.soc0 = min(1.0, max(0.0, float(soc0)))
        self.r_int = float(r_int) if r_int is not None else self.cells * 0.0008 * 60.0 / self.capacity_ah
        self.accel, self.eta = float(accel), float(eta)
        self._ocv = ocv or cell_ocv

    def init(self, ctx):
        self.soc, self.i_prev = self.soc0, 0.0

    def emf(self):
        return self.cells * float(self._ocv(self.soc))

    def stamp_A(self, A, ctx):
        a, b = self.idx
        k = self.br[0]
        if a >= 0:
            A[a, k] += 1
            A[k, a] += 1
        if b >= 0:
            A[b, k] -= 1
            A[k, b] -= 1
        A[k, k] -= self.r_int

    def stamp_b(self, rhs, ctx):
        rhs[self.br[0]] += self.emf()

    def update(self, x, ctx):
        i = x[self.br[0]]
        self.i_prev = i
        dq = i * (self.eta if i > 0 else 1.0) * ctx.dt * self.accel / (3600.0 * self.capacity_ah)
        self.soc = min(1.0, max(0.0, self.soc + dq))

    def current(self, x):
        return x[self.br[0]]

    def probes(self, x):
        return {f"I({self.name})": x[self.br[0]], f"soc({self.name})": self.soc, f"ocv({self.name})": self.emf()}
