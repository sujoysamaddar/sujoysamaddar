"""Small-signal models of DC-DC converters and compensator design.

    m = averaged_model("boost", vin=12, vout=24, L=22e-6, C=470e-6, R=6.0, rl=20e-3, rc=15e-3)
    m.gvd                      # control-to-output transfer function  vo / d   (a TF)
    m.gvg                      # line-to-output                          vo / vg
    m.zout                     # output impedance
    m.rhp_zero_hz              # boost / buck-boost right-half-plane zero
    comp = design_compensator(m.gvd, fc=2e3, pm=60, kind="type3")
    loop = comp.tf * m.gvd
    margins(loop)              # crossover, phase margin, gain margin

Models are state-space averaged (continuous conduction mode) with the inductor resistance ``rl`` and the capacitor ESR ``rc``; the
output is the output voltage (for the inverting buck-boost its magnitude).  The same converters are simulated at switching level by
``openpe.ac_sweep`` or the netlist runner, which is how these models are checked.  Peak-current-mode control and discontinuous
conduction are not covered.
"""
import math
from dataclasses import dataclass

import numpy as np


# ------------------------------------------------------------------------------------ transfer functions
def _trim(p):
    """Drop exactly-zero leading coefficients (coefficients of s-polynomials span many decades, so no relative threshold is safe)."""
    p = np.atleast_1d(np.asarray(p, float))
    k = 0
    while k < len(p) - 1 and p[k] == 0.0:
        k += 1
    return p[k:]


class TF:
    """A rational transfer function num(s) / den(s), polynomials in descending powers of s."""

    def __init__(self, num, den):
        self.num, self.den = _trim(num), _trim(den)

    def __call__(self, s):
        return np.polyval(self.num, s) / np.polyval(self.den, s)

    def at(self, f):
        """Complex gain at frequency f (Hz)."""
        return self(2j * np.pi * np.asarray(f, float))

    def freq_response(self, freqs):
        """Same dictionary form as ``openpe.tf_response`` (freq, gain, mag_db, phase_deg)."""
        freqs = np.asarray(freqs, float)
        h = self.at(freqs)
        return {"freq": freqs, "gain": np.abs(h), "mag_db": 20 * np.log10(np.abs(h) + 1e-300), "phase_deg": np.degrees(np.unwrap(np.angle(h)))}

    def __mul__(self, other):
        if isinstance(other, TF):
            return TF(np.polymul(self.num, other.num), np.polymul(self.den, other.den))
        return TF(self.num * other, self.den)

    __rmul__ = __mul__

    def __truediv__(self, other):
        return TF(np.polymul(self.num, other.den), np.polymul(self.den, other.num))

    def __add__(self, other):
        return TF(np.polyadd(np.polymul(self.num, other.den), np.polymul(other.num, self.den)), np.polymul(self.den, other.den))

    def feedback(self, other=None):
        """Closed loop  G / (1 + G H)  with H = 1 by default."""
        h = other or TF([1.0], [1.0])
        return TF(np.polymul(self.num, h.den), np.polyadd(np.polymul(self.den, h.den), np.polymul(self.num, h.num)))

    @property
    def dc_gain(self):
        return float(np.polyval(self.num, 0.0) / np.polyval(self.den, 0.0)) if abs(np.polyval(self.den, 0.0)) > 0 else math.inf

    def poles(self):
        return np.roots(self.den)

    def zeros(self):
        return np.roots(self.num)

    def poles_hz(self):
        return self.poles() / (2 * np.pi)

    def zeros_hz(self):
        return self.zeros() / (2 * np.pi)

    def is_stable(self):
        return bool(np.all(self.poles().real < 0))

    def state_space(self):
        """Controllable canonical realisation (A, B, C, D) of a proper transfer function."""
        n = len(self.den) - 1
        if len(self.num) > len(self.den):
            raise ValueError("an improper transfer function has no state-space form")
        den = self.den / self.den[0]
        num = np.concatenate([np.zeros(len(self.den) - len(self.num)), self.num]) / self.den[0]
        D = num[0]
        c = num[1:] - D * den[1:]
        if n == 0:
            return np.zeros((0, 0)), np.zeros((0, 1)), np.zeros((1, 0)), D
        A = np.zeros((n, n))
        A[0, :] = -den[1:]
        A[1:, :-1] = np.eye(n - 1)
        B = np.zeros((n, 1))
        B[0, 0] = 1.0
        return A, B, c.reshape(1, -1), D

    def step(self, t):
        """Unit-step response at the uniformly spaced times ``t`` (s), from the matrix exponential of the state-space form."""
        t = np.asarray(t, float)
        A, B, C, D = self.state_space()
        if A.shape[0] == 0:
            return np.full_like(t, D)
        dt = float(t[1] - t[0]) if len(t) > 1 else 1.0
        # exact zero-order-hold discretisation by scaling and squaring on the augmented matrix [[A, B], [0, 0]]
        n = A.shape[0]
        M = np.zeros((n + 1, n + 1))
        M[:n, :n], M[:n, n:] = A * dt, B * dt
        k = max(0, int(math.ceil(math.log2(max(np.linalg.norm(M, 1), 1e-300) / 0.25))))
        Ms = M / 2 ** k
        E = np.eye(n + 1)
        term = np.eye(n + 1)
        for i in range(1, 20):
            term = term @ Ms / i
            E = E + term
        for _ in range(k):
            E = E @ E
        Ad, Bd = E[:n, :n], E[:n, n:]
        x = np.zeros((n, 1))
        out = np.empty(len(t))
        for i in range(len(t)):
            out[i] = float((C @ x)[0, 0]) + D
            x = Ad @ x + Bd
        return out

    def __repr__(self):
        return f"TF(num={self.num.tolist()}, den={self.den.tolist()})"


def ss2tf_siso(A, B, C, D):
    """Transfer function of a single-input single-output state-space model (B a column, C a row)."""
    A = np.atleast_2d(A)
    B = np.asarray(B, float).reshape(-1, 1)
    C = np.asarray(C, float).reshape(1, -1)
    den = np.poly(A)
    num = np.poly(A - B @ C) + (float(D) - 1.0) * den
    for k in range(len(num)):                                          # cancellation residue in a leading coefficient is rounding noise, not a term
        if abs(num[k]) < 1e-9 * abs(den[k]):
            num[k] = 0.0
        else:
            break
    return TF(num, den)


# ------------------------------------------------------------------------------------ averaged converter models
TOPOLOGIES = ("buck", "boost", "buckboost")


def duty_ideal(topology, vin, vout):
    """Ideal CCM duty ratio for an output voltage magnitude ``vout``."""
    if topology == "buck":
        return vout / vin
    if topology == "boost":
        return 1.0 - vin / vout
    if topology == "buckboost":
        return vout / (vin + vout)
    raise ValueError(f"unknown topology {topology!r}; choose from {', '.join(TOPOLOGIES)}")


# per state: (g, o, k): inductor volts = g*vg - o*vo, capacitor current = k*iL - vo/R - iz
_STATES = {
    "buck": ((1.0, 1.0, 1.0), (0.0, 1.0, 1.0)),
    "boost": ((1.0, 0.0, 0.0), (1.0, 1.0, 1.0)),
    "buckboost": ((1.0, 0.0, 0.0), (0.0, 1.0, 1.0)),        # |vo| as the output: the inductor sees -|vo| when the diode conducts
}


@dataclass
class AveragedModel:
    topology: str
    vin: float
    vout: float
    duty: float
    iL: float
    L: float
    C: float
    R: float
    rl: float
    rc: float
    gvd: TF
    gvg: TF
    zout: TF

    @property
    def f0_hz(self):
        """Resonant frequency of the output filter (sqrt of the characteristic polynomial's constant term)."""
        w = math.sqrt(abs(self.gvd.den[-1] / self.gvd.den[0]))
        return w / (2 * math.pi)

    @property
    def rhp_zero_hz(self):
        """Right-half-plane zero of the control-to-output response (boost and buck-boost), or None."""
        z = self.gvd.zeros()
        rhp = [abs(x) for x in z if x.real > 1e-9 * abs(x)]
        return min(rhp) / (2 * math.pi) if rhp else None

    @property
    def esr_zero_hz(self):
        return 1.0 / (2 * math.pi * self.rc * self.C) if self.rc > 0 else None

    def to_text(self):
        z = self.rhp_zero_hz
        return (f"{self.topology}: D = {self.duty:.3f}, inductor current {self.iL:.2f} A, output filter at {self.f0_hz:.0f} Hz, "
                f"DC gain of Gvd {20 * math.log10(abs(self.gvd.dc_gain)):.1f} dB" + (f", right-half-plane zero at {z:.0f} Hz" if z else "") +
                (f", ESR zero at {self.esr_zero_hz:.0f} Hz" if self.esr_zero_hz else ""))


def averaged_model(topology, vin, vout, L, C, R, rl=0.0, rc=0.0, **parts):
    """State-space averaged CCM model with inductor resistance ``rl`` and capacitor ESR ``rc``, loaded by a resistance ``R``.  ``vout`` is the output
    voltage magnitude; the duty ratio is solved to reach it (it includes the conduction losses that ``rl`` represents).

    buck, boost, buckboost   ``L`` and ``C``
    sepic, cuk               ``L`` is the input inductor L1; give ``L2``, ``Cs`` (the coupling capacitor) and ``C`` (output); the ESR is ignored
    flyback                  ``L`` is the magnetising inductance on the primary; give the turns ratio ``n`` = Np / Ns and ``C``; the ESR is ignored"""
    if topology not in MODEL_TOPOLOGIES:
        raise ValueError(f"unknown topology {topology!r}; choose from {', '.join(MODEL_TOPOLOGIES)}")
    if topology in _STATES:
        on, off = _basic_states(topology, L, C, R, rl, rc)
    else:
        on, off = _coupled_states(topology, L, C, R, rl, parts)
    A1, B1, C1, E1 = on
    A2, B2, C2, E2 = off

    def solve(d):
        A = d * A1 + (1 - d) * A2
        B = d * B1 + (1 - d) * B2
        X = -np.linalg.solve(A, B @ np.array([vin, 0.0]))
        Cy = d * C1 + (1 - d) * C2
        return A, B, Cy, X

    f = lambda d: (lambda A, B, Cy, X: float(Cy @ X))(*solve(d)) - vout
    grid = np.linspace(1e-3, 1 - 1e-3, 500)                           # the voltage-against-duty curve of a lossy boost has a peak: take the first crossing
    vals = [f(d) for d in grid]
    cross = [k for k in range(len(grid) - 1) if vals[k] * vals[k + 1] <= 0]
    if not cross:
        raise ValueError(f"cannot reach {vout:g} V from {vin:g} V with a {topology} converter and these losses")
    lo, hi = grid[cross[0]], grid[cross[0] + 1]
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if f(lo) * f(mid) <= 0:
            hi = mid
        else:
            lo = mid
    D = 0.5 * (lo + hi)
    A, B, Cy, X = solve(D)
    E = D * E1 + (1 - D) * E2
    U = np.array([vin, 0.0])
    bd = (A1 - A2) @ X + (B1 - B2) @ U                                # how the duty ratio enters the state equations
    ed = float((C1 - C2) @ X)
    gvd = ss2tf_siso(A, bd, Cy, ed)
    gvg = ss2tf_siso(A, B[:, 0], Cy, E[0])
    gvz = ss2tf_siso(A, B[:, 1], Cy, E[1])                            # output voltage per amp of extra load current (negative)
    zout = TF(-gvz.num, gvz.den)
    return AveragedModel(topology, vin, vout, D, float(X[0]), L, C, R, rl, rc, gvd, gvg, zout)


def _basic_states(topology, L, C, R, rl, rc):
    st = _STATES[topology]
    den_rc = 1.0 + rc / R

    def mats(q):
        g, o, k = q
        a1, a2, a3 = rc * k / den_rc, 1.0 / den_rc, -rc / den_rc          # vo = a1 iL + a2 vC + a3 iz
        A = np.array([[(-o * a1 - rl) / L, -o * a2 / L], [(k - a1 / R) / C, -a2 / (R * C)]])
        B = np.array([[g / L, -o * a3 / L], [0.0, (-a3 / R - 1.0) / C]])                    # inputs: vg, iz
        return A, B, np.array([a1, a2]), np.array([0.0, a3])
    return mats(st[0]), mats(st[1])


def _coupled_states(topology, L1, C, R, rl, parts):
    """SEPIC, Cuk (states i1, i2, vc, vo) and flyback (states im, vo) in the on and off intervals; inputs (vg, iz)."""
    if topology == "flyback":
        n = float(parts["n"])
        Lm = L1
        z = np.zeros
        Aon = np.array([[-rl / Lm, 0.0], [0.0, -1.0 / (R * C)]])
        Aoff = np.array([[-rl / Lm, -n / Lm], [n / C, -1.0 / (R * C)]])                  # secondary current = n x magnetising current
        Bon = np.array([[1.0 / Lm, 0.0], [0.0, -1.0 / C]])
        Boff = np.array([[0.0, 0.0], [0.0, -1.0 / C]])                      # the source is disconnected while the secondary conducts
        Cy = np.array([0.0, 1.0])
        return (Aon, Bon, Cy, z(2)), (Aoff, Boff, Cy, z(2))
    L2, Cs = float(parts["L2"]), float(parts["Cs" if topology == "sepic" else "C1"])
    r1 = r2 = rl
    if topology == "sepic":
        Aon = np.array([[-r1 / L1, 0, 0, 0], [0, -r2 / L2, 1 / L2, 0], [0, -1 / Cs, 0, 0], [0, 0, 0, -1 / (R * C)]])
        Aoff = np.array([[-r1 / L1, 0, -1 / L1, -1 / L1], [0, -r2 / L2, 0, -1 / L2], [1 / Cs, 0, 0, 0], [1 / C, 1 / C, 0, -1 / (R * C)]])
        B = np.array([[1 / L1, 0], [0, 0], [0, 0], [0, -1 / C]])
    else:                                                                    # Cuk: output magnitude, i2 negative (flows out of the load)
        Aon = np.array([[-r1 / L1, 0, 0, 0], [0, -r2 / L2, -1 / L2, 1 / L2], [0, 1 / Cs, 0, 0], [0, -1 / C, 0, -1 / (R * C)]])
        Aoff = np.array([[-r1 / L1, 0, -1 / L1, 0], [0, -r2 / L2, 0, 1 / L2], [1 / Cs, 0, 0, 0], [0, -1 / C, 0, -1 / (R * C)]])
        B = np.array([[1 / L1, 0], [0, 0], [0, 0], [0, -1 / C]])
    Cy = np.array([0.0, 0.0, 0.0, 1.0])
    return (Aon, B, Cy, np.zeros(2)), (Aoff, B, Cy, np.zeros(2))


MODEL_TOPOLOGIES = TOPOLOGIES + ("sepic", "cuk", "flyback")


def critical_inductance(topology, vin, vout, iout, fsw):
    """Inductance (H) below which the converter enters discontinuous conduction at load current ``iout`` (ideal components)."""
    d = duty_ideal(topology, vin, vout)
    if topology == "buck":
        return (1 - d) * vout / (2 * fsw * iout)
    if topology == "boost":
        return d * (1 - d) ** 2 * vout / (2 * fsw * iout)
    return (1 - d) ** 2 * vout / (2 * fsw * iout)


def is_ccm(topology, vin, vout, iout, L, fsw):
    return L >= critical_inductance(topology, vin, vout, iout, fsw)


# ------------------------------------------------------------------------------------ discontinuous conduction
@dataclass
class DCMModel:
    topology: str
    vin: float
    vout: float
    duty: float
    k: float                    # conduction parameter 2 L / (R T)
    k_crit: float
    gvd: TF
    gvg: TF
    pole_hz: float

    def to_text(self):
        return (f"{self.topology} in DCM: D = {self.duty:.3f}, K = {self.k:.3f} (< Kcrit {self.k_crit:.3f}), "
                f"single output pole at {self.pole_hz:.0f} Hz, DC gain of Gvd {20 * math.log10(abs(self.gvd.dc_gain)):.1f} dB")


def _dcm_m(topology, d, k):
    if topology == "buck":
        return 2.0 / (1.0 + math.sqrt(1.0 + 4.0 * k / d ** 2))
    if topology == "boost":
        return 0.5 * (1.0 + math.sqrt(1.0 + 4.0 * d ** 2 / k))
    return d / math.sqrt(k)                                           # buck-boost, magnitude


def dcm_model(topology, vin, vout, L, C, R, fsw, rc=0.0):
    """Reduced-order (single-pole) small-signal model of a buck, boost or buck-boost converter in discontinuous conduction
    (Sun / Erickson).  The inductor current is no longer a state, so Gvd is a single pole with no resonance and no RHP zero:
    the compensator can be much simpler than in CCM, and a CCM-designed loop is typically over-damped here.

    Raises ValueError when the converter would be in CCM at this load (K >= Kcrit)."""
    if topology not in TOPOLOGIES:
        raise ValueError(f"DCM models exist for {', '.join(TOPOLOGIES)}")
    k = 2.0 * L * fsw / R
    m = vout / vin
    if topology == "buck":
        if not 0 < m < 1:
            raise ValueError("buck needs 0 < vout < vin")
        k_crit = 1.0 - m
        d = math.sqrt(k * m * m / (1.0 - m))
    elif topology == "boost":
        if m <= 1:
            raise ValueError("boost needs vout > vin")
        k_crit = (m - 1.0) / m ** 3
        d = math.sqrt(k * m * (m - 1.0))
    else:
        k_crit = (1.0 / (1.0 + m)) ** 2
        d = m * math.sqrt(k)
    if k >= k_crit:
        raise ValueError(f"this {topology} is in CCM (K = {k:.3f} >= Kcrit = {k_crit:.3f}); use averaged_model()")
    eps = 1e-6 * d
    gd0 = vin * (_dcm_m(topology, d + eps, k) - _dcm_m(topology, d - eps, k)) / (2 * eps)
    if topology == "buck":
        wp = (2.0 - m) / ((1.0 - m) * R * C)
    elif topology == "boost":
        wp = (2.0 * m - 1.0) / ((m - 1.0) * R * C)
    else:
        wp = 2.0 / (R * C)
    num_d = [gd0 * rc * C, gd0] if rc > 0 else [gd0]
    gvd = TF(num_d, [1.0 / wp, 1.0])
    gvg = TF([m], [1.0 / wp, 1.0])
    return DCMModel(topology, vin, vout, d, k, k_crit, gvd, gvg, wp / (2 * math.pi))


# ------------------------------------------------------------------------------------ peak current mode
@dataclass
class PeakCurrentModel:
    topology: str
    vin: float
    vout: float
    duty: float
    gvc: TF                     # control voltage -> output voltage
    gvg: TF                     # input voltage -> output voltage
    dc_gain: float
    pole_hz: float
    rhp_zero_hz: float
    sample_hz: float            # sampled-data double pole (fsw / 2)
    qp: float                   # its quality factor
    subharmonic_stable: bool

    def to_text(self):
        z = f", RHP zero {self.rhp_zero_hz:.0f} Hz" if self.rhp_zero_hz else ""
        return (f"{self.topology} peak current mode: D = {self.duty:.3f}, Gvc(0) = {self.dc_gain:.3f}, pole {self.pole_hz:.0f} Hz{z}, "
                f"sampling double pole at {self.sample_hz:.0f} Hz with Q = {self.qp:.2f}"
                + ("" if self.subharmonic_stable else "  -> SUBHARMONIC INSTABILITY: add slope compensation"))


def peak_current_model(topology, vin, vout, L, C, R, fsw, ri, se=0.0, rc=0.0, sampled=True):
    """Small-signal model of peak-current-mode control (CCM) for a buck, boost or buck-boost converter.

    ``ri`` is the current-sense gain (V/A) and ``se`` the compensating ramp slope in V/s at the comparator (se / ri is the
    equivalent current slope in A/s).  The inductor becomes a controlled current source,

        <iL> = vc / ri  -  (se / ri) D T  -  Sn D T / 2 ... (peak-to-average correction),   D = D(vo, vg),

    linearised numerically about the operating point, which gives the DC gain, the single output pole and the line gain.
    The boost and buck-boost add the right-half-plane zero  R D'^2 / L  (divided by D for the buck-boost); the buck adds the
    ESR zero.  With ``sampled=True`` the Ridley sampled-data correction 1 / (1 + s/(wn Qp) + s^2/wn^2), wn = pi fsw,
    Qp = 1 / (pi (mc D' - 1/2)), mc = 1 + Se / Sn, multiplies the response; Qp > 0 needs mc D' > 1/2 to be finite, and
    ``subharmonic_stable`` is False when D' mc < 1/2 (duty above 50 % without enough ramp).
    """
    if topology not in TOPOLOGIES:
        raise ValueError(f"peak-current models exist for {', '.join(TOPOLOGIES)}")
    T = 1.0 / fsw
    sep = se / ri                                           # compensating ramp as a current slope, A/s

    def duty(vo, vg):
        return duty_ideal(topology, vg, vo)

    def sn_of(vo, vg):
        return (vg - vo) / L if topology == "buck" else vg / L

    def iout(vc, vg, vo):
        d = duty(vo, vg)
        sn = sn_of(vo, vg)
        il = vc / ri - sep * d * T - sn * d * T / 2.0
        return il if topology == "buck" else il * (1.0 - d)

    d0 = duty(vout, vin)
    vc0 = ri * (vout / R / (1.0 if topology == "buck" else (1.0 - d0)) + sep * d0 * T + sn_of(vout, vin) * d0 * T / 2.0)
    e = 1e-6
    di_dvc = (iout(vc0 + e, vin, vout) - iout(vc0 - e, vin, vout)) / (2 * e)
    di_dvg = (iout(vc0, vin + e * vin, vout) - iout(vc0, vin - e * vin, vout)) / (2 * e * vin)
    di_dvo = (iout(vc0, vin, vout + e * vout) - iout(vc0, vin, vout - e * vout)) / (2 * e * vout)
    g_load = 1.0 / R - di_dvo                               # net conductance seen by the output capacitor
    if g_load <= 0:
        raise ValueError("the output is unstable in this operating point (negative effective damping)")
    k = 1.0 / g_load
    wp = g_load / C
    num_c, num_g = [di_dvc * k], [di_dvg * k]
    den = [1.0 / wp, 1.0]
    zeros = [rc * C] if rc > 0 and topology == "buck" else []
    for zc in zeros:
        num_c = [num_c[0] * zc, num_c[0]]
        num_g = [num_g[0] * zc, num_g[0]]
    wz = None
    if topology != "buck":
        dp = 1.0 - d0
        wz = R * dp * dp / L / (d0 if topology == "buckboost" else 1.0)
        num_c = list(np.polymul(num_c, [-1.0 / wz, 1.0]))
    sn, mc = sn_of(vout, vin), 1.0
    mc = 1.0 + sep / sn
    dprime = 1.0 - d0
    margin = mc * dprime - 0.5
    qp = 1.0 / (math.pi * margin) if margin > 0 else math.inf
    wn = math.pi * fsw
    if sampled and math.isfinite(qp):
        h_den = [1.0 / wn ** 2, 1.0 / (wn * qp), 1.0]
        den = list(np.polymul(den, h_den))
    gvc, gvg = TF(num_c, den), TF(num_g, den)
    return PeakCurrentModel(topology, vin, vout, d0, gvc, gvg, float(di_dvc * k), wp / (2 * math.pi),
                            None if wz is None else wz / (2 * math.pi), wn / (2 * math.pi), qp, margin > 0)


# ------------------------------------------------------------------------------------ loop analysis
def margins(loop, fmin=1.0, fmax=1e6, n=4000):
    """Crossover frequency (first 0 dB crossing going down), phase margin and the gain margin of a loop gain: returns a dict (fc, pm, f180, gm_db);
    the entries are None where there is no crossing."""
    f = np.logspace(math.log10(fmin), math.log10(fmax), n)
    h = loop.at(f)
    mag = 20 * np.log10(np.abs(h))
    ph = np.degrees(np.unwrap(np.angle(h)))
    out = {"fc": None, "pm": None, "f180": None, "gm_db": None}
    idx = np.where((mag[:-1] > 0) & (mag[1:] <= 0))[0]
    if len(idx):
        k = idx[0]
        t = mag[k] / (mag[k] - mag[k + 1])
        out["fc"] = float(math.exp(math.log(f[k]) + t * (math.log(f[k + 1]) - math.log(f[k]))))
        phase = ph[k] + t * (ph[k + 1] - ph[k])
        out["pm"] = float(((phase + 360.0) % 360.0) - 180.0)
    idx = np.where((ph[:-1] > -180) & (ph[1:] <= -180))[0]
    if len(idx):
        k = idx[0]
        t = (ph[k] + 180.0) / (ph[k] - ph[k + 1])
        out["f180"] = float(math.exp(math.log(f[k]) + t * (math.log(f[k + 1]) - math.log(f[k]))))
        out["gm_db"] = float(-(mag[k] + t * (mag[k + 1] - mag[k])))
    return out


@dataclass
class Compensator:
    kind: str                  # "pi", "type2", "type3" or "type3c" (integrator, complex zeros on the output filter's resonance, two poles)
    tf: TF
    gain: float
    wz: float | None = None           # zero (rad/s)
    wp: float | None = None           # pole (rad/s)
    kp: float | None = None           # PI form (kind "pi")
    ki: float | None = None
    k_factor: float | None = None

    def to_text(self):
        if self.kind == "type3c":
            return (f"type3c: K = {self.gain:.4g}, complex zeros at {self.wz / (2 * math.pi):.0f} Hz (damping {self.k_factor:.2f}), "
                    f"2 poles at {self.wp / (2 * math.pi):.0f} Hz")
        if self.kind == "pi":
            return f"PI: kp = {self.kp:.4g}, ki = {self.ki:.4g} (zero at {self.ki / self.kp / (2 * math.pi):.0f} Hz)"
        n = 2 if self.kind == "type3" else 1
        return (f"{self.kind}: K = {self.gain:.4g}, {n} zero(s) at {self.wz / (2 * math.pi):.0f} Hz, {n} pole(s) at {self.wp / (2 * math.pi):.0f} Hz "
                f"(k = {self.k_factor:.2f})")


def design_compensator(plant, fc, pm=60.0, kind="type2"):
    """Compensator for the loop gain C(s) * plant(s) to cross 0 dB at ``fc`` (Hz) with phase margin ``pm`` (degrees).
    kind 'pi'     kp + ki/s: the zero is set for the margin (needs a plant whose phase at fc is above -180 + pm - 90)
         'type2'  K (1 + s/wz) / (s (1 + s/wp)): integrator, one zero, one pole (k-factor method; up to about 90 degrees of boost)
         'type3'  K (1 + s/wz)^2 / (s (1 + s/wp)^2): two zeros and two poles for the LC output filter's -180 degrees (up to about 150 degrees)"""
    wc = 2 * math.pi * fc
    g = plant.at(fc)
    mag = abs(g)
    # unwrap the plant phase from low frequency so that a lightly damped filter reads -180 and not +180
    f = np.logspace(math.log10(fc) - 3, math.log10(fc), 400)
    phase = float(np.degrees(np.unwrap(np.angle(plant.at(f))))[-1])
    need = pm - 180.0 - phase                                          # phase the compensator must supply at fc (degrees, relative to -180)
    if kind == "pi":
        theta = min(need, -30.0) if need < -30.0 else need            # a PI cannot lag by more than 90 degrees: a plant with margin to spare gets a modest 30 degrees
        theta = max(theta, -89.0) if need < -89.0 else theta
        if need < -89.0:
            theta = -30.0                                              # the plant already gives more margin than asked
        if not -89.0 < theta < -1.0:
            raise ValueError(f"a PI compensator cannot give {need:.0f} degrees at {fc:g} Hz: use type2 or type3 or lower the crossover")
        ratio = wc * math.tan(math.radians(-theta))                    # ki / kp
        kp = 1.0 / (mag * math.sqrt(1.0 + (ratio / wc) ** 2))
        ki = kp * ratio
        return Compensator("pi", TF([kp, ki], [1.0, 0.0]), kp, kp=kp, ki=ki)
    lead = need + 90.0                                                 # the integrator costs 90 degrees; the zeros and poles supply the lead
    if lead < 0.0:                                                     # the plant gives more margin than asked: keep a small lead for the best bandwidth
        lead = 20.0 if kind == "type2" else 40.0
    if kind == "type2":
        if not 0.0 < lead < 85.0:
            raise ValueError(f"type2 needs {lead:.0f} degrees of lead at {fc:g} Hz; use type3 or move the crossover")
        k = math.tan(math.radians(lead / 2.0 + 45.0))
        wz, wp = wc / k, wc * k
        K = wc / (k * mag)
        return Compensator("type2", TF(K * np.array([1.0 / wz, 1.0]), np.polymul([1.0, 0.0], [1.0 / wp, 1.0])), K, wz, wp, k_factor=k)
    if kind == "type3":
        if not 0.0 < lead < 170.0:
            raise ValueError(f"type3 needs {lead:.0f} degrees of lead at {fc:g} Hz; lower the crossover")
        k = math.tan(math.radians(lead / 4.0 + 45.0))
        wz, wp = wc / k, wc * k
        K = wc / (k * k * mag)
        num = K * np.polymul([1.0 / wz, 1.0], [1.0 / wz, 1.0])
        den = np.polymul([1.0, 0.0], np.polymul([1.0 / wp, 1.0], [1.0 / wp, 1.0]))
        return Compensator("type3", TF(num, den), K, wz, wp, k_factor=k)
    raise ValueError("kind must be 'pi', 'type2' or 'type3'")


def resonance(plant):
    """(angular frequency, damping ratio) of the least damped complex pole pair of a plant, or None."""
    best = None
    for p in plant.poles():
        if p.imag > 1e-9 * abs(p):
            z = -p.real / abs(p)
            if best is None or z < best[1]:
                best = (abs(p), z)
    return best


def design_notch_compensator(plant, fc, zeta_z=0.4, wp_factor=3.0):
    """'type3c': C(s) = K (1 + 2 zeta s / w0 + s^2 / w0^2) / (s (1 + s / wp)^2) with the complex zeros on the plant's resonance (w0), which cancels a lightly
    damped output-filter pole pair instead of fighting it; the poles sit at ``wp_factor`` x the crossover; K sets 0 dB at ``fc``."""
    r = resonance(plant)
    if r is None:
        raise ValueError("the plant has no resonance to cancel")
    w0 = r[0]
    wc = 2 * math.pi * fc
    wp = wp_factor * wc
    shape = TF(np.array([1.0 / w0 ** 2, 2.0 * zeta_z / w0, 1.0]), np.polymul([1.0, 0.0], np.polymul([1.0 / wp, 1.0], [1.0 / wp, 1.0])))
    mag = abs(shape.at(fc) * plant.at(fc))
    K = 1.0 / mag
    return Compensator("type3c", K * shape, K, w0, wp, k_factor=zeta_z)


def auto_compensator(plant, fc_max, pm=60.0, kinds=("type2", "pi", "type3", "type3c"), fc_min=None, gm_min_db=6.0):
    """Search compensator kind and design crossover (at or below ``fc_max``) for the highest actual crossover frequency that still meets the phase
    margin ``pm`` (within 8 degrees), a gain margin of ``gm_min_db`` and a stable closed loop.  A lightly damped output filter makes the loop cross 0 dB
    more than once, so the actual crossover (first downward crossing) is measured on the loop rather than assumed.  Returns (compensator, margins dict)."""
    best = None
    fc = fc_max
    floor = fc_min or fc_max / 30.0
    while fc >= floor:
        for kind in kinds:
            cands = []
            try:
                if kind == "type3c":
                    cands = [design_notch_compensator(plant, fc, z, wf) for z in (0.3, 0.7) for wf in (2.0, 4.0, 8.0)]
                else:
                    cands = [design_compensator(plant, fc, pm, kind)]
            except ValueError:
                continue
            for comp in cands:
                loop = comp.tf * plant
                mg = margins(loop, fmin=fc / 1e3, fmax=fc * 1e3, n=1500)
                gm_ok = mg["gm_db"] is None or mg["gm_db"] > gm_min_db
                if mg["fc"] and mg["pm"] is not None and mg["pm"] > pm - 8.0 and gm_ok and loop.feedback().is_stable():
                    if best is None or mg["fc"] > 1.02 * best[1]["fc"] or (mg["fc"] > 0.98 * best[1]["fc"] and mg["pm"] > best[1]["pm"]):
                        best = (comp, mg)
        fc *= 0.85
    if best is None:
        raise ValueError("no compensator found: the plant may need a lower crossover or a different structure")
    return best


def plot_loop(plant, comp=None, fmin=10.0, fmax=1e6, save=None, title="Loop analysis"):
    """Bode plot of the plant (control-to-output) and, with a compensator, of the compensator and the loop gain, marking the crossover."""
    from ..core.plotstyle import CURVES, style
    import matplotlib
    matplotlib.use("Agg", force=False)
    import matplotlib.pyplot as plt
    f = np.logspace(math.log10(fmin), math.log10(fmax), 600)
    with style():
        fig, (a1, a2) = plt.subplots(2, 1, figsize=(8.5, 6.2), sharex=True)
        rp = plant.freq_response(f)
        a1.semilogx(f, rp["mag_db"], color=CURVES[7], label="plant Gvd")
        a2.semilogx(f, rp["phase_deg"], color=CURVES[7])
        if comp is not None:
            loop = comp.tf * plant
            rc, rl = comp.tf.freq_response(f), loop.freq_response(f)
            a1.semilogx(f, rc["mag_db"], color=CURVES[3], label="compensator")
            a1.semilogx(f, rl["mag_db"], color=CURVES[0], lw=2, label="loop gain")
            a2.semilogx(f, rc["phase_deg"], color=CURVES[3])
            a2.semilogx(f, rl["phase_deg"], color=CURVES[0], lw=2)
            mg = margins(loop, fmin, fmax)
            if mg["fc"]:
                a1.axvline(mg["fc"], color=CURVES[2], ls="--", lw=1)
                a2.axvline(mg["fc"], color=CURVES[2], ls="--", lw=1)
                a1.set_title(f"{title}: crossover {mg['fc']:.0f} Hz, phase margin {mg['pm']:.0f} deg" +
                             (f", gain margin {mg['gm_db']:.0f} dB" if mg["gm_db"] else ""), fontsize=10)
        a1.axhline(0, color="#6b7280", lw=0.8)
        a2.axhline(-180, color="#6b7280", lw=0.8)
        a1.set_ylabel("magnitude (dB)")
        a2.set_ylabel("phase (deg)")
        a2.set_xlabel("frequency (Hz)")
        a1.legend(fontsize=8)
        fig.tight_layout()
        if save:
            fig.savefig(save, dpi=140)
    return fig
