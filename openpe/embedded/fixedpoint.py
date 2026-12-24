"""Fixed-point arithmetic as an embedded target executes it.

    q = QFormat(1, 14)                 # signed 16-bit word, 1 integer bit + 14 fractional bits: range [-2, 2), resolution 2^-14
    q.from_float(0.3), q.to_float(code), q.mul(a, b), q.add(a, b)            # integer operations with rounding and saturation
    FixedPI("duty", "err", kp=0.8, ki=0.02, q=QFormat(1, 14), lo=0.0, hi=0.9)    # a PI regulator computed in integers

Every operation works on Python integers with the word length of the format, so overflow, saturation and rounding behave as in C on a
16- or 32-bit core, and :mod:`openpe.embedded.fixed_codegen` generates C whose results are bit-identical to these classes.
Rounding is "round half away from zero" in multiplications (the usual ``+ 1 << (n-1)`` before the shift is the half-up variant; the
generated code uses the same formula as this module) and saturation is the default overflow policy.
"""
import math
from dataclasses import dataclass

from ..controls.blocks import Block


@dataclass(frozen=True)
class QFormat:
    """Signed fixed-point format with ``int_bits`` integer bits (excluding sign) and ``frac_bits`` fractional bits; word = 1 + int + frac."""
    int_bits: int
    frac_bits: int
    saturate: bool = True

    def __post_init__(self):
        if self.int_bits < 0 or self.frac_bits < 1 or self.word > 64:
            raise ValueError("need int_bits >= 0, frac_bits >= 1 and a word of at most 64 bits")

    @property
    def word(self):
        return 1 + self.int_bits + self.frac_bits

    @property
    def scale(self):
        return 1 << self.frac_bits

    @property
    def lsb(self):
        return 1.0 / self.scale

    @property
    def max_code(self):
        return (1 << (self.word - 1)) - 1

    @property
    def min_code(self):
        return -(1 << (self.word - 1))

    @property
    def max_value(self):
        return self.max_code / self.scale

    @property
    def min_value(self):
        return self.min_code / self.scale

    def wrap(self, v):
        """Apply the overflow policy to an integer."""
        if self.saturate:
            return max(self.min_code, min(self.max_code, v))
        m = 1 << self.word
        v &= m - 1
        return v - m if v >= (m >> 1) else v

    def from_float(self, x):
        return self.wrap(int(math.floor(x * self.scale + 0.5)))

    def to_float(self, code):
        return code / self.scale

    def add(self, a, b):
        return self.wrap(a + b)

    def sub(self, a, b):
        return self.wrap(a - b)

    def mul(self, a, b):
        """Q multiply: (a * b + half) >> frac_bits, then overflow policy."""
        return self.wrap((a * b + (1 << (self.frac_bits - 1))) >> self.frac_bits)

    def quantisation_error(self, x):
        return self.to_float(self.from_float(x)) - x

    def __str__(self):
        return f"Q{self.int_bits + 1}.{self.frac_bits} ({self.word}-bit)"


Q15 = QFormat(0, 15)
Q31 = QFormat(0, 31)


class FixedGain(Block):
    """y = k u in fixed point: input and output are floats at the block boundary, the product is an integer operation in ``q``."""

    def __init__(self, out, inp, k, q=Q15):
        super().__init__(out, inp)
        self.q, self.k = q, k
        self.kq = q.from_float(k)
        if abs(q.to_float(self.kq) - k) > 0.5 * q.lsb + 1e-15:
            raise ValueError(f"gain {k} does not fit {q} (range {q.min_value} .. {q.max_value})")

    def step(self, u, ctx):
        return self.q.to_float(self.q.mul(self.q.from_float(u[0]), self.kq))


class FixedPI(Block):
    """PI regulator in integer arithmetic (Q-format ``q``): ``y = clamp(kp e + xi)``, ``xi += ki Ts e`` with anti-windup by clamping the integrator.

    The inputs and outputs are floats at the block boundary (they model the ADC / PWM scaling); inside, the error, gains, integrator and output are
    integer codes with saturation, exactly as the C code from :mod:`openpe.embedded.fixed_codegen` computes them.  ``ts`` is the controller's sample period: the
    regulator updates once per ``ts`` (the output is held in between, as in a periodic interrupt) and defaults to the simulation step.
    ``ki`` is the continuous integral gain (1/s); it is converted to the per-sample constant ``ki * ts`` and quantised once.
    """

    def __init__(self, out, inp, kp, ki, q=Q15, lo=None, hi=None, ts=None):
        super().__init__(out, inp)
        self.q, self.kp, self.ki_c, self.ts = q, kp, ki, ts
        self.lo = q.min_value if lo is None else lo
        self.hi = q.max_value if hi is None else hi
        self.kpq = q.from_float(kp)

    def init(self, ctx):
        ts = self.ts or ctx.dt
        self.kiq = self.q.from_float(self.ki_c * ts)
        if self.ki_c * ts and self.kiq == 0:
            raise ValueError(f"ki*Ts = {self.ki_c * ts:g} is below the resolution of {self.q} ({self.q.lsb:g}): the integral term would never move; "
                             f"use more fractional bits")
        self.lo_c, self.hi_c = self.q.from_float(self.lo), self.q.from_float(self.hi)
        self.xi, self.y, self.next_t = 0, 0, 0.0
        self.period = ts

    def step(self, u, ctx):
        if self.ts and ctx.t + 1e-12 < self.next_t:
            return self.q.to_float(self.y)
        if self.ts:
            self.next_t += self.period
            while self.next_t <= ctx.t:
                self.next_t += self.period
        q = self.q
        e = q.from_float(u[0])
        self.xi = max(self.lo_c, min(self.hi_c, q.add(self.xi, q.mul(self.kiq, e))))
        self.y = max(self.lo_c, min(self.hi_c, q.add(q.mul(self.kpq, e), self.xi)))
        return q.to_float(self.y)


class FixedQuantizer(Block):
    """Round a signal to a Q-format and back (the effect of storing a variable in that format)."""

    def __init__(self, out, inp, q=Q15):
        super().__init__(out, inp)
        self.q = q

    def step(self, u, ctx):
        return self.q.to_float(self.q.from_float(u[0]))


def sqnr_db(bits):
    """Ideal signal-to-quantisation-noise ratio of a full-scale sine: 6.02 N + 1.76 dB."""
    return 6.02 * bits + 1.76


class FixedSum(Block):
    """Signed sum of inputs in integer arithmetic: terms are added (or subtracted) in order with saturation after every operation, as a C
    chain of saturating adds does."""

    def __init__(self, out, inputs, signs="++", q=Q15):
        super().__init__(out, inputs)
        self.q = q
        self.signs = [1 if s == "+" else -1 for s in signs] if isinstance(signs, str) else [1 if s > 0 else -1 for s in signs]
        if len(self.signs) != len(self.inputs):
            raise ValueError("one sign per input")

    def step(self, u, ctx):
        q = self.q
        codes = [q.from_float(x) for x in u]
        acc = codes[0] if self.signs[0] > 0 else q.sub(0, codes[0])
        for s, c in zip(self.signs[1:], codes[1:]):
            acc = q.add(acc, c) if s > 0 else q.sub(acc, c)
        return q.to_float(acc)
