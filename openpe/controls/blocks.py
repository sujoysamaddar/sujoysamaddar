"""Control-circuit blocks.

The control circuit is a signal-flow graph evaluated once per time step,
after the power circuit has been solved (as in PSIM, the power circuit sees
control outputs from the previous step).  Each block reads named input
signals and writes one or more named output signals.

Blocks with ``feedthrough = False`` (e.g. UnitDelay) break algebraic loops.
"""
import math

import numpy as np


class Block:
    feedthrough = True
    netname = None            # name used in a netlist ('B4'), set by the parser

    def __init__(self, out, inputs=()):
        self.outputs = [out] if isinstance(out, str) else list(out)
        self.inputs = [inputs] if isinstance(inputs, str) else list(inputs)

    @property
    def name(self):
        return self.outputs[0]

    def init(self, ctx):
        pass

    def step(self, u, ctx):
        """Return output value(s) for inputs u at time ctx.t."""
        raise NotImplementedError

    # for non-feedthrough blocks
    def output(self, ctx):
        raise NotImplementedError

    def update(self, u, ctx):
        pass

    def __repr__(self):
        return f"{type(self).__name__}({self.outputs} <- {self.inputs})"


# ---------------------------------------------------------------------------
# Sources
# ---------------------------------------------------------------------------
class Constant(Block):
    def __init__(self, out, value):
        super().__init__(out)
        self.value = float(value)

    def step(self, u, ctx):
        return self.value


class SineWave(Block):
    def __init__(self, out, amp=1.0, freq=50.0, phase=0.0, offset=0.0):
        super().__init__(out)
        self.amp, self.freq, self.phase, self.offset = float(amp), float(freq), float(phase), float(offset)

    def step(self, u, ctx):
        return self.offset + self.amp * math.sin(2 * math.pi * self.freq * ctx.t + math.radians(self.phase))


def _tc(ctx):
    """Carrier sampling time.  A gate computed at time t drives the switches
    over the interval (t, t+dt]; sampling the carrier at the interval's
    midpoint removes the systematic duty-cycle bias of naive sampling."""
    return ctx.t + 0.5 * ctx.dt


class Triangle(Block):
    """Triangular carrier between vmin and vmax (starts at vmin)."""

    def __init__(self, out, freq, vmin=0.0, vmax=1.0, phase=0.0):
        super().__init__(out)
        self.freq, self.vmin, self.vmax, self.phase = float(freq), float(vmin), float(vmax), float(phase)

    def step(self, u, ctx):
        frac = (_tc(ctx) * self.freq + self.phase / 360.0) % 1.0
        tri = 2 * frac if frac < 0.5 else 2 - 2 * frac
        return self.vmin + (self.vmax - self.vmin) * tri


class Sawtooth(Block):
    def __init__(self, out, freq, vmin=0.0, vmax=1.0):
        super().__init__(out)
        self.freq, self.vmin, self.vmax = float(freq), float(vmin), float(vmax)

    def step(self, u, ctx):
        return self.vmin + (self.vmax - self.vmin) * ((_tc(ctx) * self.freq) % 1.0)


class SquareWave(Block):
    def __init__(self, out, freq, duty=0.5, vmin=0.0, vmax=1.0, delay=0.0):
        super().__init__(out)
        self.freq, self.duty, self.vmin, self.vmax, self.delay = map(float, (freq, duty, vmin, vmax, delay))

    def step(self, u, ctx):
        t = _tc(ctx)
        if t < self.delay:
            return self.vmin
        return self.vmax if ((t - self.delay) * self.freq) % 1.0 < self.duty else self.vmin


class StepSignal(Block):
    def __init__(self, out, t_step, before=0.0, after=1.0):
        super().__init__(out)
        self.t_step, self.before, self.after = float(t_step), float(before), float(after)

    def step(self, u, ctx):
        return self.after if ctx.t >= self.t_step else self.before


class Ramp(Block):
    def __init__(self, out, slope, t_start=0.0, initial=0.0, final=None):
        super().__init__(out)
        self.slope, self.t_start, self.initial, self.final = float(slope), float(t_start), float(initial), final

    def step(self, u, ctx):
        y = self.initial + self.slope * max(0.0, ctx.t - self.t_start)
        if self.final is not None:
            y = min(y, self.final) if self.slope >= 0 else max(y, self.final)
        return y


# ---------------------------------------------------------------------------
# Sensors: link from power circuit to control circuit
# ---------------------------------------------------------------------------
class VoltageSensor(Block):
    """out = gain * (V(n1) - V(n2))."""

    def __init__(self, out, n1, n2="0", gain=1.0):
        super().__init__(out)
        self.n1, self.n2, self.gain = str(n1), str(n2), float(gain)

    def step(self, u, ctx):
        return self.gain * (ctx.node_voltage(self.n1) - ctx.node_voltage(self.n2))


class CurrentSensor(Block):
    """out = gain * current of a power element."""

    def __init__(self, out, element, gain=1.0):
        super().__init__(out)
        self.element, self.gain = element, float(gain)

    def step(self, u, ctx):
        return self.gain * ctx.probe(f"I({self.element})")


class ProbeSensor(Block):
    """Read any recorded power-circuit quantity, e.g. 'speed(M1)'."""

    def __init__(self, out, key, gain=1.0):
        super().__init__(out)
        self.key, self.gain = key, float(gain)

    def step(self, u, ctx):
        return self.gain * ctx.probe(self.key)


# ---------------------------------------------------------------------------
# Math
# ---------------------------------------------------------------------------
class Gain(Block):
    def __init__(self, out, inp, k):
        super().__init__(out, inp)
        self.k = float(k)

    def step(self, u, ctx):
        return self.k * u[0]


class Sum(Block):
    """Weighted sum; signs like '+-' or a list of numbers."""

    def __init__(self, out, inputs, signs=None):
        super().__init__(out, inputs)
        if signs is None:
            signs = "+" * len(self.inputs)
        if isinstance(signs, str):
            signs = [1.0 if s == "+" else -1.0 for s in signs]
        if len(signs) != len(self.inputs):
            raise ValueError(f"Sum {out}: {len(signs)} signs for {len(self.inputs)} inputs")
        self.signs = [float(s) for s in signs]

    def step(self, u, ctx):
        return sum(s * v for s, v in zip(self.signs, u))


class Product(Block):
    def __init__(self, out, inputs):
        super().__init__(out, inputs)

    def step(self, u, ctx):
        p = 1.0
        for v in u:
            p *= v
        return p


class Divide(Block):
    def __init__(self, out, num, den, eps=1e-12):
        super().__init__(out, [num, den])
        self.eps = eps

    def step(self, u, ctx):
        d = u[1] if abs(u[1]) > self.eps else math.copysign(self.eps, u[1] or 1.0)
        return u[0] / d


class Abs(Block):
    def __init__(self, out, inp):
        super().__init__(out, inp)

    def step(self, u, ctx):
        return abs(u[0])


class Limiter(Block):
    def __init__(self, out, inp, lo, hi):
        super().__init__(out, inp)
        self.lo, self.hi = float(lo), float(hi)

    def step(self, u, ctx):
        return min(self.hi, max(self.lo, u[0]))


class RateLimiter(Block):
    def __init__(self, out, inp, rising, falling=None, ic=None):
        super().__init__(out, inp)
        self.rise = float(rising)
        self.fall = float(falling if falling is not None else rising)
        self.ic = ic

    def init(self, ctx):
        self.y = None if self.ic is None else float(self.ic)

    def step(self, u, ctx):
        if self.y is None:
            self.y = u[0]
        dy = u[0] - self.y
        dy = min(dy, self.rise * ctx.dt) if dy > 0 else max(dy, -self.fall * ctx.dt)
        self.y += dy
        return self.y


class Function(Block):
    """Arbitrary algebraic function: out = fn(*inputs) (or fn(t, *inputs)
    if with_time=True)."""

    def __init__(self, out, inputs, fn, with_time=False):
        super().__init__(out, inputs)
        self.fn, self.with_time = fn, with_time

    def step(self, u, ctx):
        return self.fn(ctx.t, *u) if self.with_time else self.fn(*u)


class PythonBlock(Block):
    """General-purpose user code block (equivalent of PSIM's C block).

    fn(t, dt, inputs, state) -> outputs   (scalar or sequence)
    ``state`` is a dict that persists between calls.
    """

    def __init__(self, outputs, inputs, fn, state=None):
        super().__init__(outputs, inputs)
        self.fn = fn
        self._state0 = dict(state or {})

    def init(self, ctx):
        self.state = dict(self._state0)

    def step(self, u, ctx):
        return self.fn(ctx.t, ctx.dt, list(u), self.state)


# ---------------------------------------------------------------------------
# Logic / comparators
# ---------------------------------------------------------------------------
class Comparator(Block):
    """1 if a > b else 0, with optional hysteresis band."""

    def __init__(self, out, a, b, hysteresis=0.0):
        super().__init__(out, [a, b])
        self.h = float(hysteresis)

    def init(self, ctx):
        self.y = 0.0

    def step(self, u, ctx):
        d = u[0] - u[1]
        if self.h == 0.0:
            self.y = 1.0 if d > 0 else 0.0
        elif d > self.h / 2:
            self.y = 1.0
        elif d < -self.h / 2:
            self.y = 0.0
        return self.y


class Logic(Block):
    """op: 'and', 'or', 'xor', 'not', 'nand', 'nor' (inputs > 0.5 are true)."""

    def __init__(self, out, inputs, op):
        super().__init__(out, inputs)
        self.op = op.lower()

    def step(self, u, ctx):
        b = [v > 0.5 for v in u]
        r = {
            "and": lambda: all(b), "or": lambda: any(b), "xor": lambda: sum(b) % 2 == 1,
            "not": lambda: not b[0], "nand": lambda: not all(b), "nor": lambda: not any(b),
        }[self.op]()
        return 1.0 if r else 0.0


class DeadTime(Block):
    """From one gate command produce complementary high/low-side gates with
    a turn-on delay of td seconds on each edge."""

    def __init__(self, out_high, out_low, inp, td):
        super().__init__([out_high, out_low], inp)
        self.td = float(td)

    def init(self, ctx):
        self.state = None
        self.t_change = -1e9

    def step(self, u, ctx):
        s = u[0] > 0.5
        if s != self.state:
            self.state, self.t_change = s, ctx.t
        ready = ctx.t - self.t_change >= self.td - 1e-15
        hi = 1.0 if (s and ready) else 0.0
        lo = 1.0 if ((not s) and ready) else 0.0
        return hi, lo


class PWM(Block):
    """Carrier-based PWM modulator.

    out = 1 when the duty/modulation input > carrier.
    carrier: 'triangle' (centre-aligned) or 'sawtooth' (edge-aligned).
    If out_comp is given a complementary output is produced too.
    """

    def __init__(self, out, duty, freq, carrier="triangle", vmin=0.0, vmax=1.0, out_comp=None, phase=0.0):
        outs = [out] if out_comp is None else [out, out_comp]
        super().__init__(outs, duty)
        self.freq, self.vmin, self.vmax, self.phase = float(freq), float(vmin), float(vmax), float(phase)
        self.carrier = carrier

    def step(self, u, ctx):
        frac = (_tc(ctx) * self.freq + self.phase / 360.0) % 1.0
        if self.carrier == "triangle":
            c = 2 * frac if frac < 0.5 else 2 - 2 * frac
        else:
            c = frac
        c = self.vmin + (self.vmax - self.vmin) * c
        g = 1.0 if u[0] > c else 0.0
        return g if len(self.outputs) == 1 else (g, 1.0 - g)


    # -- exact carrier crossings, used by the simulator's adaptive mode ---------------------------------
    def _level(self, u):
        return (u - self.vmin) / (self.vmax - self.vmin)

    def gate_at(self, t, u):
        """Continuous-time gate value (1.0 / 0.0) at absolute time ``t`` for a held modulation input ``u``."""
        frac = (t * self.freq + self.phase / 360.0) % 1.0
        c = (2 * frac if frac < 0.5 else 2 - 2 * frac) if self.carrier == "triangle" else frac
        return 1.0 if self._level(u) > c else 0.0

    def carrier_edges(self, t0, t1, u):
        """Times in (t0, t1] at which the carrier crosses the level ``u`` (the gate flips)."""
        a = self._level(u)
        if a <= 0.0 or a >= 1.0:
            return []
        fr = [a / 2, 1 - a / 2] if self.carrier == "triangle" else [a]
        ph = self.phase / 360.0
        out = []
        for f in fr:
            m0 = math.floor(t0 * self.freq + ph - f) - 1
            m1 = math.ceil(t1 * self.freq + ph - f) + 1
            for m in range(m0, m1 + 1):
                te = (m + f - ph) / self.freq
                if t0 < te <= t1:
                    out.append(te)
        return sorted(out)


class External(Block):
    """Signal written by an external controller (hardware or software in the loop, see :mod:`openpe.hil`); ``ic`` until the first value arrives."""

    def __init__(self, out, name=None, ic=0.0):
        super().__init__(out)
        self.key, self.ic = name or out, float(ic)

    def step(self, u, ctx):
        return ctx.ext.get(self.key, self.ic)


class PeakCurrentMode(Block):
    """Peak-current-mode modulator: a clock sets the gate, and it resets when the sensed current plus the compensating ramp reaches
    the control voltage,  ri * i + se * (t - t_clock) >= vc.

    inputs ``il`` (inductor / switch current, A) and ``vc`` (control voltage, V); ``fclk`` clock (Hz), ``ri`` sense gain (V/A), ``se`` ramp slope
    (V/s).  The gate is evaluated once per time step, so the trip instant is quantised to one step: use 500+ steps per clock period
    when comparing with the model of :func:`openpe.smallsignal.peak_current_model`.
    """

    def __init__(self, out, il, vc, fclk, ri=1.0, se=0.0, out_comp=None):
        outs = [out] if out_comp is None else [out, out_comp]
        super().__init__(outs, [il, vc])
        self.fclk, self.ri, self.se = float(fclk), float(ri), float(se)
        if self.fclk <= 0 or self.ri <= 0:
            raise ValueError("PeakCurrentMode needs fclk > 0 and ri > 0")

    def init(self, ctx):
        self.state, self.t_clk = 0.0, -1.0

    def step(self, u, ctx):
        il, vc = u
        t = ctx.t + 0.5 * ctx.dt                       # the gate drives the interval (t, t + dt]
        period = 1.0 / self.fclk
        if self.t_clk < 0 or t - self.t_clk >= period - 1e-12:
            self.t_clk = math.floor(t * self.fclk + 1e-9) / self.fclk
            self.state = 1.0
        if self.ri * il + self.se * (t - self.t_clk) >= vc:
            self.state = 0.0
        return self.state if len(self.outputs) == 1 else (self.state, 1.0 - self.state)


# ---------------------------------------------------------------------------
# Dynamic blocks
# ---------------------------------------------------------------------------
class Integrator(Block):
    """Trapezoidal integrator k*∫u dt with optional output clamping."""

    def __init__(self, out, inp, k=1.0, ic=0.0, lo=None, hi=None):
        super().__init__(out, inp)
        self.k, self.ic, self.lo, self.hi = float(k), float(ic), lo, hi

    def init(self, ctx):
        self.y, self.u_prev = self.ic, None

    def step(self, u, ctx):
        up = u[0] if self.u_prev is None else self.u_prev
        self.y += self.k * ctx.dt * 0.5 * (u[0] + up)
        if self.lo is not None:
            self.y = max(self.lo, self.y)
        if self.hi is not None:
            self.y = min(self.hi, self.y)
        self.u_prev = u[0]
        return self.y


class PI(Block):
    """PI controller kp*e + ki*∫e dt with output limits and anti-windup
    (integration is stopped while the output saturates)."""

    def __init__(self, out, inp, kp, ki, lo=-math.inf, hi=math.inf, ic=0.0):
        super().__init__(out, inp)
        self.kp, self.ki, self.lo, self.hi, self.ic = float(kp), float(ki), float(lo), float(hi), float(ic)

    def init(self, ctx):
        self.xi, self.e_prev = self.ic, None

    def step(self, u, ctx):
        e = u[0]
        ep = e if self.e_prev is None else self.e_prev
        xi_new = self.xi + self.ki * ctx.dt * 0.5 * (e + ep)
        y = self.kp * e + xi_new
        if y > self.hi:
            y = self.hi
            if e < 0:
                self.xi = xi_new
        elif y < self.lo:
            y = self.lo
            if e > 0:
                self.xi = xi_new
        else:
            self.xi = xi_new
        self.e_prev = e
        return y


class PID(Block):
    """PID with filtered derivative: kp*e + ki∫e + kd*s/(1+s*tf) e."""

    def __init__(self, out, inp, kp, ki, kd, tf=None, lo=-math.inf, hi=math.inf):
        super().__init__(out, inp)
        self.kp, self.ki, self.kd = float(kp), float(ki), float(kd)
        self.tf, self.lo, self.hi = tf, float(lo), float(hi)

    def init(self, ctx):
        self.xi, self.e_prev, self.d = 0.0, None, 0.0
        self.tf_ = self.tf if self.tf is not None else 10 * ctx.dt

    def step(self, u, ctx):
        e = u[0]
        ep = e if self.e_prev is None else self.e_prev
        a = ctx.dt / (self.tf_ + ctx.dt)
        self.d = (1 - a) * self.d + a * self.kd * (e - ep) / ctx.dt
        xi_new = self.xi + self.ki * ctx.dt * 0.5 * (e + ep)
        y = self.kp * e + xi_new + self.d
        sat = min(self.hi, max(self.lo, y))
        if sat == y or (y > self.hi and e < 0) or (y < self.lo and e > 0):
            self.xi = xi_new
        self.e_prev = e
        return sat


def _tustin(num, den, dt):
    """Discretise H(s)=num/den (descending powers of s) with the bilinear
    transform. Returns (b, a) of H(z) with a[0] = 1."""
    num = np.atleast_1d(np.asarray(num, float))
    den = np.atleast_1d(np.asarray(den, float))
    n = len(den) - 1
    if len(num) - 1 > n:
        raise ValueError("transfer function must be proper")
    num = np.concatenate([np.zeros(n + 1 - len(num)), num])
    k = 2.0 / dt
    zm = np.poly1d([1.0, -1.0])  # (z - 1)
    zp = np.poly1d([1.0, 1.0])   # (z + 1)
    b = np.poly1d([0.0])
    a = np.poly1d([0.0])
    for i in range(n + 1):
        p = n - i  # power of s
        term = (k ** p) * (zm ** p) * (zp ** (n - p))
        b = b + num[i] * term
        a = a + den[i] * term
    b = np.concatenate([np.zeros(n + 1 - len(b.coeffs)), b.coeffs])
    a = np.concatenate([np.zeros(n + 1 - len(a.coeffs)), a.coeffs])
    return b / a[0], a / a[0]


class TransferFunction(Block):
    """Continuous transfer function num(s)/den(s), coefficients in
    descending powers of s, discretised with Tustin's method."""

    def __init__(self, out, inp, num, den):
        super().__init__(out, inp)
        self.num, self.den = list(num), list(den)

    def init(self, ctx):
        self.b, self.a = _tustin(self.num, self.den, ctx.dt)
        self.z = np.zeros(max(len(self.a), len(self.b)) - 1)

    def step(self, u, ctx):
        x = u[0]
        b, a, z = self.b, self.a, self.z
        y = b[0] * x + (z[0] if len(z) else 0.0)
        for i in range(len(z)):
            nxt = z[i + 1] if i + 1 < len(z) else 0.0
            z[i] = nxt + b[i + 1] * x - a[i + 1] * y
        return float(y)


class LowPass(TransferFunction):
    """First-order low-pass filter with cut-off fc (Hz)."""

    def __init__(self, out, inp, fc):
        wc = 2 * math.pi * float(fc)
        super().__init__(out, inp, [wc], [1.0, wc])


class PR(TransferFunction):
    """Proportional-resonant controller  kp + kr 2 wc s / (s^2 + 2 wc s + w0^2): the resonance at ``f0`` gives (almost) infinite gain at the
    fundamental, so an AC reference is tracked without steady-state error (grid-connected and standalone inverters); ``fc`` (Hz) sets the width of
    the resonance (1 - 5 Hz), which keeps it from being too sensitive to a frequency drift.  Discretised with the bilinear transform pre-warped
    at f0 so that the resonance sits exactly at the right frequency whatever the step."""

    def __init__(self, out, inp, kp, kr, f0, fc=1.0):
        self.kp, self.kr, self.f0, self.fc = float(kp), float(kr), float(f0), float(fc)
        w0, wc = 2 * math.pi * self.f0, 2 * math.pi * self.fc
        den = [1.0, 2 * wc, w0 * w0]
        num = [self.kp, 2 * wc * self.kp + 2 * wc * self.kr, self.kp * w0 * w0]
        super().__init__(out, inp, num, den)

    def init(self, ctx):
        w0 = 2 * math.pi * self.f0
        # pre-warping: use k = w0 / tan(w0 dt / 2) in place of 2 / dt by rescaling time, so that the resonance is exact
        dt_eff = 2.0 * math.tan(w0 * ctx.dt / 2.0) / w0
        self.b, self.a = _tustin(self.num, self.den, dt_eff)
        self.z = np.zeros(max(len(self.a), len(self.b)) - 1)


class SOGI(Block):
    """Second-order generalised integrator: from one AC signal produce its in-phase component (``alpha``) and the quadrature component 90 degrees behind
    (``beta``) at the frequency ``f0``, filtering harmonics.  The building block of single-phase PLLs and of single-phase dq control.
    ``k`` sets the bandwidth (1.414 = critically damped)."""

    def __init__(self, out_alpha, out_beta, inp, f0, k=1.414):
        super().__init__([out_alpha, out_beta], inp)
        self.f0, self.k = float(f0), float(k)

    def init(self, ctx):
        w = 2 * math.pi * self.f0
        A = np.array([[-self.k * w, -w], [w, 0.0]])
        B = np.array([[self.k * w], [0.0]])
        n = 2
        M = np.zeros((n + 1, n + 1))
        M[:n, :n], M[:n, n:] = A * ctx.dt, B * ctx.dt
        E, term = np.eye(n + 1), np.eye(n + 1)
        for i in range(1, 25):
            term = term @ M / i
            E = E + term
        self.Ad, self.Bd = E[:n, :n], E[:n, n:]
        self.x = np.zeros((2, 1))

    def step(self, u, ctx):
        y = (float(self.x[0, 0]), float(self.x[1, 0]))
        self.x = self.Ad @ self.x + self.Bd * u[0]
        return y


class Quantizer(Block):
    """Quantise a signal to 2^bits levels between ``lo`` and ``hi`` (the resolution of a digital PWM counter or an ADC)."""

    def __init__(self, out, inp, bits, lo=0.0, hi=1.0):
        super().__init__(out, inp)
        self.bits, self.lo, self.hi = int(bits), float(lo), float(hi)
        if self.bits < 1:
            raise ValueError("bits must be at least 1")

    def step(self, u, ctx):
        levels = 2 ** self.bits - 1
        x = min(max((u[0] - self.lo) / (self.hi - self.lo), 0.0), 1.0)
        return self.lo + round(x * levels) / levels * (self.hi - self.lo)


class UnitDelay(Block):
    """Output equals the input of the previous time step (breaks loops)."""
    feedthrough = False

    def __init__(self, out, inp, ic=0.0):
        super().__init__(out, inp)
        self.ic = float(ic)

    def init(self, ctx):
        self.y = self.ic

    def output(self, ctx):
        return self.y

    def update(self, u, ctx):
        self.y = u[0]


class SampleHold(Block):
    """Zero-order hold sampling at fs (Hz): models a digital controller's ADC."""

    def __init__(self, out, inp, fs, ic=0.0):
        super().__init__(out, inp)
        self.ts, self.ic = 1.0 / float(fs), float(ic)

    def init(self, ctx):
        self.y, self.next_t = self.ic, 0.0

    def step(self, u, ctx):
        if ctx.t + 1e-12 >= self.next_t:
            self.y = u[0]
            self.next_t += self.ts
            while self.next_t <= ctx.t:
                self.next_t += self.ts
        return self.y


class MPPT(Block):
    """Maximum-power-point tracker for a photovoltaic converter.  Inputs: PV voltage and PV current (feed it averaged
    values, e.g. through LOWPASS blocks, not the switching ripple).  Output: the converter duty ratio.

    algo   'po'  perturb and observe: step the duty; keep going while the power rises, reverse when it falls
           'inc' incremental conductance: move toward the point where dI/dV = -I/V
    step   duty step per update;  ts the update period (s);  d0 the start duty;  lo, hi duty limits
    pol    sign of d(PV voltage)/d(duty): -1 (the default) for a boost, and for a buck feeding a battery or a resistor, where a
           larger duty draws more current from the panel and pulls its voltage down; +1 for a converter driven the other way round
    The output is the duty; the power of the last sample is kept in ``p_last``.
    """

    def __init__(self, out, v, i, algo="po", step=0.005, ts=1e-3, d0=0.5, lo=0.05, hi=0.95, pol=-1.0):
        super().__init__(out, [v, i])
        self.algo = str(algo).lower()
        if self.algo not in ("po", "inc"):
            raise ValueError("MPPT algo must be 'po' or 'inc'")
        self.step_size, self.ts, self.d0 = float(step), float(ts), float(d0)
        self.lo, self.hi = float(lo), float(hi)
        self.pol = 1.0 if float(pol) >= 0 else -1.0

    def init(self, ctx):
        self.d, self.next_t = self.d0, 0.0
        self.v_prev = self.i_prev = self.p_prev = None
        self.dir = 1.0                       # the direction of the last duty move (+1 raises it)
        self.p_last = 0.0

    def step(self, u, ctx):
        if ctx.t + 1e-12 < self.next_t:
            return self.d
        self.next_t += self.ts
        while self.next_t <= ctx.t:
            self.next_t += self.ts
        v, i = float(u[0]), float(u[1])
        p = v * i
        self.p_last = p
        if self.v_prev is not None:
            if self.algo == "po":
                if p < self.p_prev - 1e-9 * max(1.0, abs(self.p_prev)):
                    self.dir = -self.dir
                self.d += self.dir * self.step_size
            else:
                dv, di = v - self.v_prev, i - self.i_prev
                if abs(dv) < 1e-6:
                    move = 0.0 if abs(di) < 1e-6 else (1.0 if di > 0 else -1.0)    # irradiance change at constant voltage
                else:
                    err = di / dv + i / max(v, 1e-6)          # > 0: left of the MPP, raise the voltage
                    move = 0.0 if abs(err) * max(v, 1e-6) < 0.002 * max(abs(i), 1e-6) else (1.0 if err > 0 else -1.0)
                self.d += self.pol * move * self.step_size
                self.dir = self.pol * move or self.dir
        else:                                # the first sample: perturb once so that the next sample shows a slope
            self.d += self.dir * self.step_size
        self.d = min(self.hi, max(self.lo, self.d))
        self.v_prev, self.i_prev, self.p_prev = v, i, p
        return self.d


class MovingAverage(Block):
    """Average of the input over one period of freq (e.g. a mean meter)."""

    def __init__(self, out, inp, freq):
        super().__init__(out, inp)
        self.freq = float(freq)

    def init(self, ctx):
        n = max(1, int(round(1.0 / (self.freq * ctx.dt))))
        self.buf = np.zeros(n)
        self.k, self.s, self.count = 0, 0.0, 0

    def step(self, u, ctx):
        self.s += u[0] - self.buf[self.k]
        self.buf[self.k] = u[0]
        self.k = (self.k + 1) % len(self.buf)
        self.count = min(self.count + 1, len(self.buf))
        return self.s / self.count


class RMSMeter(MovingAverage):
    """Running RMS over one period of freq."""

    def step(self, u, ctx):
        return math.sqrt(max(0.0, super().step([u[0] * u[0]], ctx)))


# ---------------------------------------------------------------------------
# Coordinate transforms (motor drives / grid inverters)
# ---------------------------------------------------------------------------
class ABCtoDQ(Block):
    """Amplitude-invariant Park transform. outputs (d, q, 0)."""

    def __init__(self, out_d, out_q, a, b, c, theta, out_0=None, offset=0.0):
        outs = [out_d, out_q] + ([out_0] if out_0 else [])
        super().__init__(outs, [a, b, c, theta])
        self.offset = float(offset)          # added to theta: -pi/2 for a PM machine whose phase-a EMF is cos(theta)

    def step(self, u, ctx):
        a, b, c, th = u
        th = th + self.offset
        k = 2.0 / 3.0
        d = k * (a * math.cos(th) + b * math.cos(th - 2 * math.pi / 3) + c * math.cos(th + 2 * math.pi / 3))
        q = -k * (a * math.sin(th) + b * math.sin(th - 2 * math.pi / 3) + c * math.sin(th + 2 * math.pi / 3))
        z = (a + b + c) / 3.0
        return (d, q, z) if len(self.outputs) == 3 else (d, q)


class DQtoABC(Block):
    """Inverse Park transform. outputs (a, b, c)."""

    def __init__(self, out_a, out_b, out_c, d, q, theta, offset=0.0):
        super().__init__([out_a, out_b, out_c], [d, q, theta])
        self.offset = float(offset)

    def step(self, u, ctx):
        d, q, th = u
        th = th + self.offset
        return tuple(d * math.cos(th - s) - q * math.sin(th - s) for s in (0.0, 2 * math.pi / 3, -2 * math.pi / 3))


class PLL(Block):
    """Simple single-phase-input SRF-free PLL for a sine signal of nominal
    frequency f0: outputs (theta, freq). Uses a quadrature (sin*cos) phase
    detector followed by a PI loop filter and a 2*f0 notch via averaging."""

    def __init__(self, out_theta, out_freq, inp, f0, kp=None, ki=None):
        super().__init__([out_theta, out_freq], inp)
        self.f0 = float(f0)
        self.kp = kp if kp is not None else 2 * math.pi * self.f0 * 0.5
        self.ki = ki if ki is not None else (2 * math.pi * self.f0) ** 2 * 0.05

    def init(self, ctx):
        self.theta, self.xi = 0.0, 0.0
        n = max(1, int(round(1.0 / (2 * self.f0 * ctx.dt))))
        self.buf, self.k, self.s = np.zeros(n), 0, 0.0

    def step(self, u, ctx):
        err = u[0] * math.cos(self.theta)
        self.s += err - self.buf[self.k]
        self.buf[self.k] = err
        self.k = (self.k + 1) % len(self.buf)
        e = self.s / len(self.buf)
        self.xi += self.ki * e * ctx.dt
        w = 2 * math.pi * self.f0 + self.kp * e + self.xi
        self.theta = (self.theta + w * ctx.dt) % (2 * math.pi)
        return self.theta, w / (2 * math.pi)


class PLL3(Block):
    """Three-phase synchronous-reference-frame PLL.  Inputs: the three phase voltages a, b, c; outputs: theta (rad, wrapped to 0..2 pi), frequency (Hz) and vd.

    Clarke transform ``alpha = a``, ``beta = (b - c) / sqrt(3)``, Park rotation by the estimated angle gives ``vd = V cos(theta_s - theta)`` and ``vq = V sin(theta_s - theta)``; a PI loop on
    ``vq / vn`` drives it to zero, so at lock ``theta`` equals the phase angle of ``a`` for ``a = V cos(theta_s)`` and ``vd`` is the amplitude.  ``vn`` is the nominal amplitude that normalises the loop (default 1:
    feed per-unit signals or set it), ``kp`` and ``ki`` (rad/s per unit, rad/s^2 per unit) default to a 40 Hz bandwidth, well damped.
    """

    def __init__(self, out_theta, out_freq, out_vd, a, b, c, f0=50.0, kp=None, ki=None, vn=1.0):
        super().__init__([out_theta, out_freq, out_vd], [a, b, c])
        self.f0, self.vn = float(f0), float(vn)
        wn = 2 * math.pi * 40.0
        self.kp = float(kp) if kp is not None else 2 * 0.8 * wn
        self.ki = float(ki) if ki is not None else wn * wn
        if self.f0 <= 0 or self.vn <= 0:
            raise ValueError("f0 and vn must be > 0")

    def init(self, ctx):
        self.theta, self.xi = 0.0, 0.0

    def step(self, u, ctx):
        a, b, c = u
        alpha, beta = a, (b - c) / math.sqrt(3.0)
        vd = math.cos(self.theta) * alpha + math.sin(self.theta) * beta
        vq = -math.sin(self.theta) * alpha + math.cos(self.theta) * beta
        e = vq / self.vn
        self.xi += self.ki * e * ctx.dt
        w = 2 * math.pi * self.f0 + self.kp * e + self.xi
        self.theta = (self.theta + w * ctx.dt) % (2 * math.pi)
        return self.theta, w / (2 * math.pi), vd


class MinMax(Block):
    """Smallest (``op='min'``) or largest (``'max'``) of any number of inputs."""

    def __init__(self, out, inputs, op="max"):
        super().__init__(out, inputs)
        if op not in ("min", "max"):
            raise ValueError("op must be 'min' or 'max'")
        self.op = op

    def step(self, u, ctx):
        return min(u) if self.op == "min" else max(u)


class SRLatch(Block):
    """Set-reset latch: inputs set and reset (> 0.5 is true); output 1 after a set, 0 after a reset, held otherwise; reset wins when both are true (``set_dominant=True`` reverses that)."""

    def __init__(self, out, s, r, set_dominant=False, ic=0.0):
        super().__init__(out, [s, r])
        self.set_dominant, self.ic = bool(set_dominant), float(ic)

    def init(self, ctx):
        self.q = 1.0 if self.ic > 0.5 else 0.0

    def step(self, u, ctx):
        s, r = u[0] > 0.5, u[1] > 0.5
        if s and r:
            self.q = 1.0 if self.set_dominant else 0.0
        elif s:
            self.q = 1.0
        elif r:
            self.q = 0.0
        return self.q


class OnDelay(Block):
    """On-delay timer: the output goes 1 only after the input (> 0.5) has been true for ``delay`` seconds and returns to 0 as soon as it drops (debounce, start-up sequencing, trip filters)."""

    def __init__(self, out, inp, delay):
        super().__init__(out, inp)
        self.delay = float(delay)
        if self.delay < 0:
            raise ValueError("delay must be >= 0")

    def init(self, ctx):
        self.since = None

    def step(self, u, ctx):
        if u[0] > 0.5:
            if self.since is None:
                self.since = ctx.t
            return 1.0 if ctx.t - self.since >= self.delay - 1e-12 else 0.0
        self.since = None
        return 0.0


class OffDelay(Block):
    """Off-delay timer: the output follows the input going up at once and holds 1 for ``delay`` seconds after the input (> 0.5) falls (fan overrun, hold-up, ride-through)."""

    def __init__(self, out, inp, delay):
        super().__init__(out, inp)
        self.delay = float(delay)
        if self.delay < 0:
            raise ValueError("delay must be >= 0")

    def init(self, ctx):
        self.fell = None
        self.y = 0.0

    def step(self, u, ctx):
        if u[0] > 0.5:
            self.fell, self.y = None, 1.0
        elif self.y > 0.5:
            if self.fell is None:
                self.fell = ctx.t
            if ctx.t - self.fell >= self.delay - 1e-12:
                self.y, self.fell = 0.0, None
        return self.y


class OneShot(Block):
    """Monostable: a rising edge of the input (> 0.5) starts an output pulse of ``width`` seconds; the input is ignored while the pulse runs (not retriggerable)."""

    def __init__(self, out, inp, width):
        super().__init__(out, inp)
        self.width = float(width)
        if self.width <= 0:
            raise ValueError("width must be > 0")

    def init(self, ctx):
        self.t_start, self.prev = None, False

    def step(self, u, ctx):
        hi = u[0] > 0.5
        if hi and not self.prev and self.t_start is None:
            self.t_start = ctx.t
        self.prev = hi
        if self.t_start is not None:
            if ctx.t - self.t_start < self.width - 1e-12:
                return 1.0
            self.t_start = None
        return 0.0


class Counter(Block):
    """Counts rising edges of the input (> 0.5); an optional second input resets it to zero and ``modulo`` wraps it (a frequency divider / pulse skipper)."""

    def __init__(self, out, inp, reset=None, modulo=None):
        super().__init__(out, [inp] + ([reset] if reset else []))
        self.modulo = int(modulo) if modulo is not None else None
        if self.modulo is not None and self.modulo < 1:
            raise ValueError("modulo must be >= 1")

    def init(self, ctx):
        self.n, self.prev = 0, False

    def step(self, u, ctx):
        hi = u[0] > 0.5
        if len(u) > 1 and u[1] > 0.5:
            self.n = 0
        elif hi and not self.prev:
            self.n += 1
            if self.modulo:
                self.n %= self.modulo
        self.prev = hi
        return float(self.n)


class Mux(Block):
    """Selector: the first input is the index (rounded, clamped to the range) and the output is the input it picks among the rest."""

    def __init__(self, out, sel, choices):
        super().__init__(out, [sel] + list(choices))
        if len(choices) < 2:
            raise ValueError("a multiplexer needs at least two data inputs")

    def step(self, u, ctx):
        k = int(round(u[0]))
        return u[1 + min(max(k, 0), len(u) - 2)]


class PeakHold(Block):
    """Peak detector: follows the input upwards at once and otherwise decays exponentially with time constant ``tau`` (like a diode charging a capacitor that discharges through a resistor),
    never falling below the input; ``tau = 0`` holds the maximum forever."""

    def __init__(self, out, inp, tau=0.0):
        super().__init__(out, inp)
        self.tau = float(tau)

    def init(self, ctx):
        self.y = None

    def step(self, u, ctx):
        x = u[0]
        if self.y is None or x >= self.y:
            self.y = x
        elif self.tau > 0:
            self.y = max(x, self.y * math.exp(-ctx.dt / self.tau))
        return self.y


class DeadBand(Block):
    """Dead zone: zero for |x| <= width, and x shrunk towards zero by ``width`` outside it (no jump at the edge)."""

    def __init__(self, out, inp, width=0.1):
        super().__init__(out, inp)
        self.width = float(width)
        if self.width < 0:
            raise ValueError("width must be >= 0")

    def step(self, u, ctx):
        x = u[0]
        return 0.0 if abs(x) <= self.width else x - math.copysign(self.width, x)


class LookupTable(Block):
    """Piecewise-linear table y = f(x) through the points (xs[k], ys[k]).
    Outside the table the output is held at the end value, or extended along
    the end slopes when ``extrapolate=True``."""

    def __init__(self, out, inp, xs, ys, extrapolate=False):
        super().__init__(out, inp)
        self.xs = [float(v) for v in xs]
        self.ys = [float(v) for v in ys]
        if len(self.xs) != len(self.ys) or len(self.xs) < 2:
            raise ValueError("LookupTable needs xs and ys of the same length (at least 2 points)")
        if any(b <= a for a, b in zip(self.xs, self.xs[1:])):
            raise ValueError("LookupTable xs must be strictly increasing")
        self.extrapolate = bool(extrapolate)

    def step(self, u, ctx):
        x = u[0]
        if self.extrapolate and x < self.xs[0]:
            return self.ys[0] + (x - self.xs[0]) * (self.ys[1] - self.ys[0]) / (self.xs[1] - self.xs[0])
        if self.extrapolate and x > self.xs[-1]:
            return self.ys[-1] + (x - self.xs[-1]) * (self.ys[-1] - self.ys[-2]) / (self.xs[-1] - self.xs[-2])
        return float(np.interp(x, self.xs, self.ys))


class SVPWM(Block):
    """Space-vector (min-max common-mode injection) modulator for a three-phase
    inverter: three phase-voltage references -> three duty cycles in 0..1.

        duty_k = 1/2 + (v_k - (max(v) + min(v))/2) / vdc

    The injected common-mode term lets the phase references reach vdc/sqrt(3)
    (15 % more than plain sine PWM, which stops at vdc/2) without
    over-modulation.  Feed the three duties to PWM blocks.
    """

    def __init__(self, out_a, out_b, out_c, a, b, c, vdc=1.0):
        super().__init__([out_a, out_b, out_c], [a, b, c])
        self.vdc = float(vdc)
        if self.vdc <= 0:
            raise ValueError("SVPWM vdc must be > 0")

    def step(self, u, ctx):
        vcm = 0.5 * (max(u) + min(u))
        return tuple(min(1.0, max(0.0, 0.5 + (v - vcm) / self.vdc)) for v in u)

