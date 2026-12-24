"""Conducted-EMI pre-compliance: LISN, spectrum, CISPR limits and filter sizing.

    from openpe import emi
    node = emi.add_lisn(circuit, supply="vsrc", eut="in")     # 50 uH / 50 ohm LISN, returns the measurement node
    res = circuit.simulate(dt, t_end)
    f, dbuv = emi.spectrum_dbuv(res.last(5e-3).t, res.last(5e-3)["V(" + node + ")"])
    rep = emi.check(f, dbuv, standard="cispr32", cls="B")
    print(rep)                                                  # worst margin, frequency, pass/fail
    L, C = emi.lc_filter(f_sw=100e3, attenuation_db=45, z0=5)   # first-guess DM filter

The spectrum is the FFT of a window of the recorded waveform (Hann-weighted,
single-sided RMS, in dB microvolts).  The simulator's sampling limits the
band to dt-Nyquist: a 10 ns step reaches 50 MHz.  Compared with a quasi-peak
receiver this is a peak-ish estimate, so a pass here with a small margin is
only a pre-compliance indication.
"""
import math
from dataclasses import dataclass

import numpy as np

# (f_hz, limit_dBuV) break-points, linear in log(f) between them (CISPR 32 / EN 55032 mains port)
LIMITS = {
    ("cispr32", "A", "qp"): [(150e3, 79), (500e3, 79), (500e3, 73), (30e6, 73)],
    ("cispr32", "A", "avg"): [(150e3, 66), (500e3, 66), (500e3, 60), (30e6, 60)],
    ("cispr32", "B", "qp"): [(150e3, 66), (500e3, 56), (500e3, 56), (5e6, 56), (5e6, 60), (30e6, 60)],
    ("cispr32", "B", "avg"): [(150e3, 56), (500e3, 46), (500e3, 46), (5e6, 46), (5e6, 50), (30e6, 50)],
}


def limit_dbuv(f, standard="cispr32", cls="B", detector="qp"):
    """Limit line (dBuV) at frequencies ``f`` (Hz); NaN outside 150 kHz - 30 MHz."""
    pts = LIMITS[(standard.lower(), cls.upper(), detector.lower())]
    f = np.asarray(f, float)
    out = np.full(f.shape, np.nan)
    for (f0, l0), (f1, l1) in zip(pts[:-1], pts[1:]):
        if f1 == f0:
            continue
        m = (f >= f0) & (f <= f1)
        out[m] = l0 + (l1 - l0) * (np.log10(f[m]) - math.log10(f0)) / (math.log10(f1) - math.log10(f0))
    return out


def spectrum_dbuv(t, v, window="hann"):
    """Single-sided spectrum of a uniformly sampled voltage in dB microvolts (RMS per bin)."""
    t = np.asarray(t, float)
    v = np.asarray(v, float)
    n = len(v)
    if n < 16:
        raise ValueError("need at least 16 samples")
    dt = (t[-1] - t[0]) / (n - 1)
    v = v - v.mean()
    w = np.hanning(n) if window == "hann" else np.ones(n)
    spec = np.fft.rfft(v * w)
    amp = 2 * np.abs(spec) / w.sum() / math.sqrt(2)          # RMS amplitude of each line
    f = np.fft.rfftfreq(n, dt)
    return f, 20 * np.log10(np.maximum(amp, 1e-12) / 1e-6)


def add_lisn(circuit, supply, eut, name="LISN", ground="0", l=50e-6, r=50.0, c_couple=0.1e-6, c_supply=1e-6):
    """Insert a CISPR-16 LISN (one line) between a supply node and the equipment under test.

    The supply side is decoupled by ``c_supply``; the EUT side sees ``l`` in series with the supply
    and a ``c_couple`` + ``r`` branch whose resistor voltage is the measurement.  Returns the
    name of the measurement node.
    """
    mid = f"{name}_m"
    circuit.C(f"{name}_Cs", supply, ground, c_supply)
    circuit.L(f"{name}_L", supply, eut, l)
    circuit.C(f"{name}_Cc", eut, mid, c_couple)
    circuit.R(f"{name}_R", mid, ground, r)
    return mid


@dataclass
class EMIReport:
    standard: str
    cls: str
    detector: str
    worst_freq: float
    worst_margin_db: float
    passed: bool
    f: np.ndarray | None = None
    level: np.ndarray | None = None
    limit: np.ndarray | None = None

    def __repr__(self):
        v = "PASS" if self.passed else "FAIL"
        return (f"EMI {self.standard.upper()} class {self.cls} ({self.detector.upper()}): {v}, worst margin "
                f"{self.worst_margin_db:+.1f} dB at {self.worst_freq / 1e3:.0f} kHz")


def check(f, dbuv, standard="cispr32", cls="B", detector="qp", margin_db=0.0):
    """Compare a spectrum with the limit; positive margin = below the limit."""
    f = np.asarray(f, float)
    dbuv = np.asarray(dbuv, float)
    lim = limit_dbuv(f, standard, cls, detector)
    ok = ~np.isnan(lim)
    if not ok.any():
        raise ValueError("spectrum has no points between 150 kHz and 30 MHz; use a smaller time step / longer window")
    marg = lim[ok] - dbuv[ok]
    i = int(np.argmin(marg))
    return EMIReport(standard, cls.upper(), detector, float(f[ok][i]), float(marg[i]), bool(marg[i] >= margin_db),
                     f[ok], dbuv[ok], lim[ok])


def lc_filter(f_sw, attenuation_db, z0=1.0, harmonic=1, damping=0.0):
    """Corner of a 2nd-order LC differential-mode filter giving ``attenuation_db`` at ``f_sw * harmonic``.

    ``z0`` is the characteristic impedance sqrt(L/C) you want (low = big C, small L).  Returns (L, C).
    Attenuation of a 2nd-order filter is 40 dB/decade above the corner.
    """
    fc = f_sw * harmonic / 10 ** (attenuation_db / 40.0)
    w = 2 * math.pi * fc
    return z0 / w, 1.0 / (z0 * w)


def cm_choke_inductance(f_corner, z_noise=50.0, cy=2.2e-9):
    """Common-mode choke for a CM filter with Y capacitors ``cy``: lc corner at ``f_corner`` -> L (H)."""
    w = 2 * math.pi * f_corner
    return 1.0 / (w * w * 2 * cy)
