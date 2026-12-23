"""Photovoltaic module model: the single-diode equivalent circuit fitted from datasheet values.

    mod = PVModule.from_datasheet(voc=37.6, isc=8.85, vmp=30.2, imp=8.28, cells=60, ki=0.0005)
    v, i = mod.iv_curve(g=800, t_cell=45)             # I-V curve at 800 W/m2 and a 45 degC cell
    vmp, imp, pmp = mod.mpp(1000, 25)
    arr = mod.scaled(series=12, parallel=2)           # a uniform array behaves as one module with scaled parameters
    v, i = mod.string_curve([1000, 1000, 400] * 4, 25)  # four modules, one substring of each shaded: bypass diodes act

The equivalent circuit (per module of ``cells`` series cells)

    I = Iph - I0 (exp((V + I Rs) / a) - 1) - (V + I Rs) / Rsh

with the usual dependence on irradiance G and cell temperature T (De Soto et al.): Iph follows G and the short-circuit
temperature coefficient, I0 follows T^3 exp(-Eg / kT), a = n cells k T / q scales with T, and Rsh grows as the irradiance falls.
Rs, Rsh, I0 and Iph at the reference condition are found so that the curve passes exactly through the datasheet's
short-circuit, open-circuit and maximum-power points (with dP/dV = 0 at the latter).
"""
import math

import numpy as np

Q = 1.602176634e-19
K = 1.380649e-23
EG = 1.121                       # silicon band gap (eV)
G_REF, T_REF = 1000.0, 25.0


def _exp(x):
    return math.exp(min(x, 120.0))


class PVModule:
    """A PV module (or a uniform array treated as one) in the single-diode model."""

    def __init__(self, iph_ref, i0_ref, rs, rsh_ref, a_ref, isc, voc, vmp, imp, ki=0.0005, cells=60, n=1.3, substrings=3, eg=EG):
        self.iph_ref, self.i0_ref, self.rs, self.rsh_ref, self.a_ref = iph_ref, i0_ref, rs, rsh_ref, a_ref
        self.isc, self.voc, self.vmp, self.imp = isc, voc, vmp, imp
        self.ki = ki                                           # short-circuit current temperature coefficient (fraction of Isc per K)
        self.cells, self.n, self.substrings = cells, n, substrings
        self.eg = eg                                           # effective band gap (eV): sets the Voc temperature coefficient

    # ------------------------------------------------------------------ construction
    @classmethod
    def from_datasheet(cls, voc, isc, vmp, imp, cells=60, ki=0.0005, n=None, substrings=3, kv=None):
        """Fit the model to a datasheet: open-circuit voltage, short-circuit current, maximum-power voltage and current at
        1000 W/m2 and 25 degC, the number of series cells, and the Isc temperature coefficient (per K as a fraction of Isc).
        ``n`` is the diode ideality factor; by default the first of 1.2, 1.1, 1.3, 1.0 ... that gives a consistent fit is used.
        ``kv`` is the open-circuit voltage temperature coefficient (fraction of Voc per K, negative, e.g. -0.003): the effective band
        gap is calibrated to reproduce it (default: silicon's 1.121 eV)."""
        if not (0 < vmp < voc and 0 < imp < isc):
            raise ValueError("a module needs 0 < Vmp < Voc and 0 < Imp < Isc")
        trials = [n] if n is not None else [1.2, 1.1, 1.3, 1.0, 1.4, 1.5, 1.6, 1.8, 2.0]
        err = None
        for nn in trials:
            try:
                mod = cls._fit(voc, isc, vmp, imp, cells, ki, nn, substrings)
            except ValueError as exc:
                err = exc
                continue
            if kv is not None:
                mod._calibrate_kv(kv)
            return mod
        raise err

    def _calibrate_kv(self, kv):
        """Choose the effective band gap so that Voc changes by kv * Voc per kelvin (bisection)."""
        target = kv * self.voc * 20.0
        lo, hi = 0.3, 3.0
        for _ in range(60):
            self.eg = 0.5 * (lo + hi)
            if self.voc_at(G_REF, T_REF + 20.0) - self.voc > target:       # drops too little: needs a larger gap
                lo = self.eg
            else:
                hi = self.eg

    @classmethod
    def _fit(cls, voc, isc, vmp, imp, cells, ki, n, substrings):
        a = n * cells * K * (T_REF + 273.15) / Q
        rs0 = 0.4 * (voc - vmp) / imp
        rsh0 = 5.0 * vmp / max(isc - imp, 1e-3)
        i00 = (isc - voc / rsh0) / (_exp(voc / a) - 1.0)
        x = np.array([isc * (1 + rs0 / rsh0) / isc, math.log(i00), math.log(rs0), math.log(rsh0)])

        lo_b, hi_b = np.array([0.5, -90.0, -9.0, 0.0]), np.array([1.5, -5.0, 2.5, 13.0])      # keep the unknowns physical

        def resid(x):
            x = np.clip(x, lo_b, hi_b)
            iph, i0, rs, rsh = x[0] * isc, math.exp(x[1]), math.exp(x[2]), math.exp(x[3])
            vd = vmp + imp * rs
            g = i0 / a * _exp(vd / a) + 1.0 / rsh
            return np.array([
                (iph - i0 * (_exp(isc * rs / a) - 1.0) - isc * rs / rsh - isc) / isc,
                (iph - i0 * (_exp(voc / a) - 1.0) - voc / rsh) / isc,
                (iph - i0 * (_exp(vd / a) - 1.0) - vd / rsh - imp) / isc,
                (g / (1.0 + g * rs) - imp / vmp) * vmp / imp])

        for _ in range(200):
            f = resid(x)
            if np.max(np.abs(f)) < 1e-12:
                break
            jac = np.empty((4, 4))
            for j in range(4):
                h = 1e-7 * max(1.0, abs(x[j]))
                dx = np.zeros(4)
                dx[j] = h
                jac[:, j] = (resid(x + dx) - f) / h
            try:
                step = np.linalg.solve(jac, -f)
            except np.linalg.LinAlgError:
                break
            lam = 1.0
            while lam > 1e-6 and np.max(np.abs(resid(x + lam * step))) > np.max(np.abs(f)):      # damped Newton
                lam *= 0.5
            x = np.clip(x + lam * step, lo_b, hi_b)
        else:
            raise ValueError("the datasheet values do not give a consistent single-diode model (try another n)")
        if np.max(np.abs(resid(x))) > 1e-6:
            raise ValueError("the datasheet fit did not converge (try another ideality factor n)")
        return cls(x[0] * isc, math.exp(x[1]), math.exp(x[2]), math.exp(x[3]), a, isc, voc, vmp, imp, ki, cells, n, substrings)

    def scaled(self, series=1, parallel=1):
        """The same module wired ``series`` in series and ``parallel`` strings in parallel, as a single equivalent module."""
        s, p = float(series), float(parallel)
        return PVModule(self.iph_ref * p, self.i0_ref * p, self.rs * s / p, self.rsh_ref * s / p, self.a_ref * s, self.isc * p, self.voc * s,
                        self.vmp * s, self.imp * p, self.ki, int(self.cells * s), self.n, self.substrings, self.eg)

    def substring(self):
        """One bypass-diode substring of the module (a third of the cells by default)."""
        k = float(self.substrings)
        return PVModule(self.iph_ref, self.i0_ref, self.rs / k, self.rsh_ref / k, self.a_ref / k, self.isc, self.voc / k, self.vmp / k, self.imp,
                        self.ki, int(self.cells / k), self.n, 1, self.eg)

    # ------------------------------------------------------------------ operating condition
    def params(self, g=G_REF, t_cell=T_REF):
        """(Iph, I0, a, Rs, Rsh) at irradiance g (W/m2) and cell temperature t_cell (degC)."""
        g = max(float(g), 1e-3)
        tk, tr = t_cell + 273.15, T_REF + 273.15
        iph = g / G_REF * (self.iph_ref + self.ki * self.isc * (t_cell - T_REF))
        i0 = self.i0_ref * (tk / tr) ** 3 * math.exp(self.eg * Q / K * (1.0 / tr - 1.0 / tk))
        return iph, i0, self.a_ref * tk / tr, self.rs, self.rsh_ref * G_REF / g

    def current(self, v, g=G_REF, t_cell=T_REF, i_guess=None):
        """Terminal current (A, positive when generating) at terminal voltage v."""
        iph, i0, a, rs, rsh = self.params(g, t_cell)
        i = iph - v / rsh if i_guess is None else i_guess
        for _ in range(60):
            e = _exp((v + i * rs) / a)
            f = iph - i0 * (e - 1.0) - (v + i * rs) / rsh - i
            df = -i0 * rs / a * e - rs / rsh - 1.0
            step = f / df
            i -= step
            if abs(step) < 1e-12 * max(1.0, abs(i)):
                break
        return i

    def didv(self, v, i, g=G_REF, t_cell=T_REF):
        """Slope dI/dV of the I-V curve at (v, i) (negative)."""
        iph, i0, a, rs, rsh = self.params(g, t_cell)
        gd = i0 / a * _exp((v + i * rs) / a) + 1.0 / rsh
        return -gd / (1.0 + gd * rs)

    def voltage(self, i, g=G_REF, t_cell=T_REF):
        """Terminal voltage (V) that carries current i: negative when i exceeds the photocurrent (a shaded module in a series string)."""
        iph, i0, a, rs, rsh = self.params(g, t_cell)
        v = 0.0
        if i < iph:
            v = a * math.log(max((iph - i) / i0, 1.0)) - i * rs
        else:
            v = -(i - iph) * rsh - i * rs
        for _ in range(80):
            e = _exp((v + i * rs) / a)
            f = iph - i0 * (e - 1.0) - (v + i * rs) / rsh - i
            df = -i0 / a * e - 1.0 / rsh
            step = f / df
            v -= step
            if abs(step) < 1e-12 * max(1.0, abs(v)):
                break
        return v

    # ------------------------------------------------------------------ curves
    def voc_at(self, g=G_REF, t_cell=T_REF):
        return self.voltage(0.0, g, t_cell)

    def isc_at(self, g=G_REF, t_cell=T_REF):
        return self.current(0.0, g, t_cell)

    def iv_curve(self, g=G_REF, t_cell=T_REF, points=200):
        v = np.linspace(0.0, self.voc_at(g, t_cell), points)
        i, last = np.empty(points), None
        for k, vk in enumerate(v):
            last = self.current(float(vk), g, t_cell, last)
            i[k] = last
        return v, i

    def mpp(self, g=G_REF, t_cell=T_REF):
        """(Vmp, Imp, Pmp) by golden-section search on the power curve."""
        lo, hi = 0.0, self.voc_at(g, t_cell)
        gr = (math.sqrt(5.0) - 1.0) / 2.0
        c, d = hi - gr * (hi - lo), lo + gr * (hi - lo)
        p = lambda v: v * self.current(v, g, t_cell)       # noqa: E731
        fc, fd = p(c), p(d)
        for _ in range(60):
            if fc > fd:
                hi, d, fd = d, c, fc
                c = hi - gr * (hi - lo)
                fc = p(c)
            else:
                lo, c, fc = c, d, fd
                d = lo + gr * (hi - lo)
                fd = p(d)
        v = 0.5 * (lo + hi)
        i = self.current(v, g, t_cell)
        return v, i, v * i

    # ------------------------------------------------------------------ partial shading
    def string_curve(self, substring_g, t_cell=T_REF, bypass=True, v_bypass=0.7, points=600):
        """I-V curve of a series string whose bypass-diode substrings see the irradiances ``substring_g`` (one value per
        substring, W/m2, in series order).  Each substring is bypassed by a diode that clamps its voltage at -v_bypass.
        Returns (V, I) sorted by voltage; the power curve of a partially shaded string can have several maxima."""
        sub = self.substring()
        g = [float(x) for x in substring_g]
        i_max = max(sub.isc_at(x, t_cell) for x in g) * 1.02
        amps = np.linspace(0.0, i_max, points)
        v = np.empty(points)
        for k, i in enumerate(amps):
            tot = 0.0
            for gx in g:
                vs = sub.voltage(float(i), gx, t_cell)
                tot += max(vs, -v_bypass) if bypass else vs
            v[k] = tot
        order = np.argsort(v)
        return v[order], amps[order]

    def string_mpp(self, substring_g, t_cell=T_REF, bypass=True):
        """Global maximum power point (V, I, P) of a partially shaded string, with its local maxima as a list of (V, P)."""
        v, i = self.string_curve(substring_g, t_cell, bypass)
        p = v * i
        mask = v >= 0
        v, i, p = v[mask], i[mask], p[mask]
        k = int(np.argmax(p))
        return float(v[k]), float(i[k]), float(p[k]), peaks(v, p)


def peaks(v, p, min_rel=0.05):
    """Local maxima of a power curve as a list of (V, P), ignoring ripples below ``min_rel`` of the global maximum."""
    out = []
    pm = float(np.max(p))
    for k in range(1, len(p) - 1):
        if p[k] > p[k - 1] and p[k] >= p[k + 1] and p[k] > min_rel * pm:
            out.append((float(v[k]), float(p[k])))
    return out
