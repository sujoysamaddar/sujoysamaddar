"""Harmonic studies: frequency scan (resonance search) and harmonic voltage distortion.

    scan = frequency_scan(ps, "MV", h_max=40)          # |Z| seen at the bus versus harmonic order
    scan.parallel_resonances, scan.series_resonances   # harmonic orders of the peaks / dips
    study = harmonic_analysis(ps)                      # voltages from the ps.add_harmonic_source(...) injections
    print(study.to_text())                             # THD and individual distortion vs IEEE 519 limits

The network is rebuilt at every harmonic order h: line, transformer and source reactances scale with h
(optionally resistances with sqrt(h) for skin effect), capacitor susceptance with h, reactors with 1/h,
tuned filters as series R-L-C branches, loads as a parallel R-L equivalent of their P and Q.
Harmonic sources are ideal current injections (spectrum in % of rated fundamental current).
"""
import math
from dataclasses import dataclass, field

import numpy as np

from .loadflow import load_flow
from .system import PowerSystemError

# IEEE 519-2014 / 2022 voltage distortion limits at the PCC: (THD %, individual %) by nominal bus voltage
def ieee519_limits(kv):
    if kv <= 1.0:
        return 8.0, 5.0
    if kv <= 69.0:
        return 5.0, 3.0
    if kv <= 161.0:
        return 2.5, 1.5
    return 1.5, 1.0


def harmonic_ybus(ps, h, skin=False):
    """Bus admittance matrix (pu) at harmonic order ``h`` (rotating machines and utilities as sub-transient reactances)."""
    idx = ps.index()
    n = len(idx)
    Y = np.zeros((n, n), complex)
    base = ps.base_mva
    sk = math.sqrt(h) if skin else 1.0

    def series(f, t, z, b=0.0):
        y = 1.0 / z
        Y[f, f] += y + 0.5j * b
        Y[t, t] += y + 0.5j * b
        Y[f, t] -= y
        Y[t, f] -= y

    for br in ps.branches.values():
        if br.in_service:
            series(idx[br.frm], idx[br.to], complex(br.r * sk, br.x * h), br.b * h)
    for u in ps.utilities.values():
        if u.in_service:
            zmag = base / u.mva_sc
            r = zmag / math.sqrt(1 + u.xr ** 2)
            Y[idx[u.bus], idx[u.bus]] += 1.0 / complex(r * sk, r * u.xr * h)
    for g in ps.generators.values():
        if g.in_service:
            k = base / g.mva
            x2 = g.x2 if g.x2 is not None else g.xd2
            Y[idx[g.bus], idx[g.bus]] += 1.0 / complex(g.ra * k * sk, x2 * k * h)
    for m in ps.motors.values():
        if m.in_service:
            zmag = (1.0 / m.lrc) * base / m.mva
            ang = math.acos(m.pf_start)
            Y[idx[m.bus], idx[m.bus]] += 1.0 / complex(zmag * math.cos(ang) * sk, zmag * math.sin(ang) * h)
    for l in ps.loads.values():
        if l.in_service:
            i = idx[l.bus]
            Y[i, i] += l.p_mw / base
            if l.q_mvar:
                Y[i, i] += -1j * l.q_mvar / base / h          # inductive (q > 0) susceptance falls as 1/h
    for s in ps.shunts.values():
        if s.in_service:
            i = idx[s.bus]
            b = s.mvar / base
            Y[i, i] += 1j * b * h if b > 0 else 1j * b / h
    for f in ps.filters.values():
        if f.in_service:
            i = idx[f.bus]
            q = f.mvar / base
            xc = 1.0 / (q * (1.0 - 1.0 / f.tuned_h ** 2))     # net fundamental Mvar = 1/(Xc - Xl)
            xl = xc / f.tuned_h ** 2
            r = (xl * f.tuned_h / f.q_factor) if f.q_factor else 0.0
            Y[i, i] += 1.0 / complex(r, h * xl - xc / h)
    return Y


@dataclass
class ScanResult:
    bus: str
    h: np.ndarray
    z_ohm: np.ndarray
    z_pu: np.ndarray
    parallel_resonances: list = field(default_factory=list)
    series_resonances: list = field(default_factory=list)

    def at(self, h):
        return float(np.interp(h, self.h, self.z_ohm))


def frequency_scan(ps, bus, h_max=50.0, step=0.05, skin=False):
    """Driving-point impedance at ``bus`` from h = step to ``h_max``; resonances are its local peaks / dips."""
    if bus not in ps.buses:
        raise PowerSystemError(f"unknown bus {bus!r}")
    k = ps.index()[bus]
    zb = ps.zbase(ps.buses[bus].kv)
    hs = np.arange(step, h_max + step / 2, step)
    z = np.empty(len(hs))
    for j, h in enumerate(hs):
        Y = harmonic_ybus(ps, float(h), skin)
        z[j] = abs(np.linalg.solve(Y, np.eye(len(Y))[:, k])[k])
    res = ScanResult(bus, hs, z * zb, z)
    for j in range(1, len(hs) - 1):
        if z[j] > z[j - 1] and z[j] >= z[j + 1] and z[j] > 1.05 * min(z[max(0, j - 40)], z[min(len(z) - 1, j + 40)]):
            res.parallel_resonances.append(float(hs[j]))
        if z[j] < z[j - 1] and z[j] <= z[j + 1] and z[j] < 0.95 * max(z[max(0, j - 40)], z[min(len(z) - 1, j + 40)]):
            res.series_resonances.append(float(hs[j]))
    return res


@dataclass
class HarmonicResult:
    system: object
    orders: list
    v1: dict                                   # fundamental voltage (pu) per bus
    vh: dict                                   # bus -> {h: |V_h| in % of fundamental}
    thd: dict                                  # bus -> THD_V %
    limits: dict
    violations: list = field(default_factory=list)

    def to_text(self):
        orders = self.orders
        head = f"{'bus':<10}{'kV':>8}{'THD %':>8}{'limit':>7}  " + "".join(f"{'h' + str(h):>7}" for h in orders)
        rows = [head]
        for b in self.thd:
            thd_lim, ind_lim = self.limits[b]
            flag = "  EXCEEDS" if any(v[0] == b for v in self.violations) else ""
            rows.append(f"{b:<10}{self.system.buses[b].kv:8.3f}{self.thd[b]:8.2f}{thd_lim:7.1f}  "
                        + "".join(f"{self.vh[b].get(h, 0.0):7.2f}" for h in orders) + flag)
        rows.append("individual harmonic voltages in % of the fundamental; limits per IEEE 519 by bus voltage class")
        for b, what, value, limit in self.violations:
            rows.append(f"  ! {b}: {what} {value:.2f} % > {limit:.1f} %")
        return "\n".join(rows)


def harmonic_analysis(ps, skin=False):
    """Harmonic voltage distortion at every bus from the registered harmonic sources."""
    if not ps.harmonic_sources:
        raise PowerSystemError("no harmonic sources: use ps.add_harmonic_source(...)")
    idx = ps.index()
    names = list(idx)
    try:
        lf = load_flow(ps, source_impedance=True)
        v1 = {b.name: b.vm for b in lf.buses} if lf.converged else {n: 1.0 for n in names}
    except PowerSystemError:
        v1 = {n: 1.0 for n in names}
    orders = sorted({h for s in ps.harmonic_sources.values() for h in s.spectrum})
    vh = {n: {} for n in names}
    acc = {n: 0.0 for n in names}
    for h in orders:
        I = np.zeros(len(names), complex)
        for s in ps.harmonic_sources.values():
            if h in s.spectrum:
                I[idx[s.bus]] += (s.spectrum[h] / 100.0) * (s.mva / ps.base_mva)       # pu on the system base, V = 1 pu
        V = np.linalg.solve(harmonic_ybus(ps, h, skin), I)
        for n in names:
            pct = 100.0 * abs(V[idx[n]]) / v1[n]
            vh[n][h] = pct
            acc[n] += pct ** 2
    thd = {n: math.sqrt(acc[n]) for n in names}
    limits = {n: ieee519_limits(ps.buses[n].kv) for n in names}
    viol = []
    for n in names:
        if thd[n] > limits[n][0]:
            viol.append((n, "THD", thd[n], limits[n][0]))
        for h, v in vh[n].items():
            if v > limits[n][1]:
                viol.append((n, f"h{h}", v, limits[n][1]))
    return HarmonicResult(ps, orders, v1, vh, thd, limits, viol)
