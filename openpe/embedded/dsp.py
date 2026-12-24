"""Digital filters for firmware: biquad (IIR) and FIR design, coefficient quantisation, fixed-point implementation and C generation.

    sos = butterworth_lowpass(order=4, fc=2e3, fs=50e3)            # list of (b0, b1, b2, a1, a2) biquad sections (a0 = 1)
    y = filter_float(sos, x)
    q = QFormat(1, 14)
    qs = quantize_sections(sos, q)                                  # coefficient rounding (watch the poles move)
    y_fx = filter_fixed(sos, x, q, state_frac=...)                  # the exact integer arithmetic of the C code
    pole_shift(sos, q)                                              # largest pole displacement caused by quantising the coefficients
    stable(sos)                                                     # all poles inside the unit circle
    c_src = generate_c(sos, "lp4", q)                               # int32 direct-form-I C function, bit-exact with filter_fixed
    notch(f0, q_factor, fs), fir_lowpass(taps, fc, fs, window="hamming"), moving_average(n)

Biquad sections are direct form I with a 64-bit accumulator: ``acc = b0 x + b1 x1 + b2 x2 - a1 y1 - a2 y2`` with coefficients in Q(frac) (``a`` stored negated is avoided for clarity),
output rounded half-up and saturated back to the word; high-order or narrow-band filters need second-order sections and enough fractional bits, because quantised poles near the unit circle can
move outside it: use :func:`pole_shift` and :func:`stable` before committing to a word length.
"""
import cmath
import math

import numpy as np

from .fixedpoint import QFormat


# ------------------------------------------------------------------------------------------ design
def butterworth_lowpass(order, fc, fs):
    """Second-order sections of a Butterworth low-pass (bilinear transform with pre-warping)."""
    if order < 1 or not 0 < fc < fs / 2:
        raise ValueError("order >= 1 and 0 < fc < fs/2")
    k = math.tan(math.pi * fc / fs)
    sos = []
    for i in range(order // 2):
        theta = math.pi * (2 * i + 1) / (2 * order)
        d = 1.0 + 2.0 * k * math.sin(theta) + k * k
        b0 = k * k / d
        sos.append((b0, 2 * b0, b0, 2.0 * (k * k - 1.0) / d, (1.0 - 2.0 * k * math.sin(theta) + k * k) / d))
    if order % 2:
        d = 1.0 + k
        sos.append((k / d, k / d, 0.0, (k - 1.0) / d, 0.0))
    return sos


def notch(f0, q_factor, fs):
    w0 = 2 * math.pi * f0 / fs
    alpha = math.sin(w0) / (2.0 * q_factor)
    a0 = 1.0 + alpha
    return [(1.0 / a0, -2.0 * math.cos(w0) / a0, 1.0 / a0, -2.0 * math.cos(w0) / a0, (1.0 - alpha) / a0)]


def fir_lowpass(taps, fc, fs, window="hamming"):
    if taps < 3 or taps % 2 == 0:
        raise ValueError("use an odd number of taps (at least 3) for a linear-phase low-pass")
    m = np.arange(taps) - (taps - 1) / 2
    h = np.sinc(2 * fc / fs * m) * 2 * fc / fs
    w = {"hamming": np.hamming, "hann": np.hanning, "blackman": np.blackman, "rect": np.ones}[window](taps)
    h = h * w
    return h / h.sum()


def moving_average(n):
    return np.full(n, 1.0 / n)


# ------------------------------------------------------------------------------------------ analysis
def freq_response(sos, freqs, fs):
    z = np.exp(2j * math.pi * np.asarray(freqs, float) / fs)
    h = np.ones_like(z)
    for b0, b1, b2, a1, a2 in sos:
        h *= (b0 + b1 / z + b2 / z ** 2) / (1.0 + a1 / z + a2 / z ** 2)
    return h


def poles(sos):
    out = []
    for _, _, _, a1, a2 in sos:
        disc = cmath.sqrt(a1 * a1 - 4.0 * a2)
        out += [(-a1 + disc) / 2.0, (-a1 - disc) / 2.0]
    return out


def stable(sos):
    return all(abs(p) < 1.0 for p in poles(sos))


def quantize_coeff(c, q):
    return q.to_float(q.from_float(c))


def quantize_sections(sos, q):
    return [tuple(quantize_coeff(c, q) for c in s) for s in sos]


def pole_shift(sos, q):
    """Largest distance between the poles of the ideal and the coefficient-quantised filter (matched by nearest pole)."""
    p0, p1 = poles(sos), poles(quantize_sections(sos, q))
    return max(min(abs(a - b) for b in p1) for a in p0)


# ------------------------------------------------------------------------------------------ run
def filter_float(sos, x):
    y = np.asarray(x, float)
    for b0, b1, b2, a1, a2 in sos:
        out = np.zeros_like(y)
        x1 = x2 = y1 = y2 = 0.0
        for n, xn in enumerate(y):
            yn = b0 * xn + b1 * x1 + b2 * x2 - a1 * y1 - a2 * y2
            out[n] = yn
            x2, x1, y2, y1 = x1, xn, y1, yn
        y = out
    return y


def filter_fixed(sos, x, q, coef_frac=None):
    """Integer implementation: input / output codes of format ``q``, coefficients Q(coef_frac) (default 14 fractional bits, or ``q.frac_bits`` if larger), 64-bit accumulate, round half up, saturate.  Returns output codes."""
    cf = coef_frac if coef_frac is not None else max(14, q.frac_bits)
    codes = [q.from_float(v) if not isinstance(v, (int, np.integer)) else int(v) for v in x]
    for b0, b1, b2, a1, a2 in sos:
        c = [int(round(v * (1 << cf))) for v in (b0, b1, b2, a1, a2)]
        x1 = x2 = y1 = y2 = 0
        out = []
        for xn in codes:
            acc = c[0] * xn + c[1] * x1 + c[2] * x2 - c[3] * y1 - c[4] * y2
            yn = (acc + (1 << (cf - 1))) >> cf
            yn = max(q.min_code, min(q.max_code, yn))
            out.append(yn)
            x2, x1, y2, y1 = x1, xn, y1, yn
        codes = out
    return codes


def generate_c(sos, name, q, coef_frac=None):
    """C source of the cascade (int32 states, int64 accumulator), bit-exact with :func:`filter_fixed`."""
    cf = coef_frac if coef_frac is not None else max(14, q.frac_bits)
    rows = ",\n    ".join("{" + ", ".join(str(int(round(v * (1 << cf)))) for v in s) + "}" for s in sos)
    n = len(sos)
    return f"""#include <stdint.h>
/* {n} biquad section(s), direct form I, inputs/outputs in Q{q.int_bits}.{q.frac_bits}, coefficients in Q{cf} */
#define {name.upper()}_SECTIONS {n}
static const int32_t {name}_c[{n}][5] = {{
    {rows}
}};
typedef struct {{ int32_t x1, x2, y1, y2; }} {name}_state_t;
static {name}_state_t {name}_s[{n}];

int32_t {name}_step(int32_t x)
{{
    for (int i = 0; i < {name.upper()}_SECTIONS; ++i) {{
        int64_t acc = (int64_t){name}_c[i][0] * x + (int64_t){name}_c[i][1] * {name}_s[i].x1 + (int64_t){name}_c[i][2] * {name}_s[i].x2
                    - (int64_t){name}_c[i][3] * {name}_s[i].y1 - (int64_t){name}_c[i][4] * {name}_s[i].y2;
        int64_t y = (acc + ((int64_t)1 << ({cf} - 1))) >> {cf};
        if (y > {q.max_code}) y = {q.max_code};
        if (y < {q.min_code}) y = {q.min_code};
        {name}_s[i].x2 = {name}_s[i].x1; {name}_s[i].x1 = x;
        {name}_s[i].y2 = {name}_s[i].y1; {name}_s[i].y1 = (int32_t)y;
        x = (int32_t)y;
    }}
    return x;
}}
"""
