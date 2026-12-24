"""Transient stability: classical multi-machine model.

    ts = TransientStability(ps)                       # runs a load flow, builds the internal-EMF model
    run = ts.simulate(Fault("B2", t_on=0.1, t_clear=0.2), t_end=3.0)
    run.stable, run.max_angle_deg
    cct = ts.critical_clearing_time(Fault("B2", t_on=0.1))

Each generator is a constant EMF E' behind its transient reactance Xd' with the swing equation

    d(delta)/dt = w_s (w - 1),   2 H d(w)/dt = Pm - Pe - D (w - 1)

Utilities act as infinite buses (fixed angle, no dynamics).  Loads are constant impedance; the
network is reduced to the machine internal nodes (Kron reduction) for the pre-fault, faulted and
post-fault configurations.  A fault is a bolted (or impedance ``zf``) three-phase short at a bus,
cleared at ``t_clear`` optionally with branches tripped.  The system is declared unstable when any
machine's angle (relative to the centre of inertia, or to the infinite bus) exceeds 180 degrees.
"""
import math
from dataclasses import dataclass

import numpy as np

from .loadflow import branch_admittances, load_flow, shunt_admittances
from .system import PowerSystemError


@dataclass
class Fault:
    bus: str
    t_on: float = 0.1
    t_clear: float | None = None                 # s; None = never cleared
    zf: complex = 1e-6j                   # fault impedance (pu on the system base)
    trip: tuple = ()                      # branch names opened when the fault is cleared


@dataclass
class StabilityRun:
    t: np.ndarray
    machines: list
    delta_deg: np.ndarray                 # (nt, nm) absolute rotor angles
    rel_deg: np.ndarray                   # relative to the COI / infinite bus
    omega: np.ndarray
    pe: np.ndarray
    stable: bool
    max_angle_deg: float
    first_swing_peak: float


class TransientStability:
    def __init__(self, ps, base_lf=None):
        self.ps = ps
        self.lf = base_lf or load_flow(ps)
        if not self.lf.converged:
            raise PowerSystemError("the pre-fault load flow did not converge")
        self.idx = ps.index()
        self.names = list(self.idx)
        self._machines()

    def _machines(self):
        ps, lf, base = self.ps, self.lf, self.ps.base_mva
        self.m_names, self.m_bus, self.m_x, self.m_H, self.m_D, self.m_inf, E0 = [], [], [], [], [], [], []
        for src, (p, q) in lf.generation.items():
            if src in ps.generators and ps.generators[src].inverter_based:
                continue                                         # inverter sources are represented as negative loads below
            if src in ps.generators:
                g = ps.generators[src]
                x = g.xd1 * base / g.mva
                H, D, inf = g.H * g.mva / base, g.D, False
            else:
                u = ps.utilities[src]
                x = base / u.mva_sc
                H, D, inf = 1e9, 0.0, True
            bus = (ps.generators[src] if src in ps.generators else ps.utilities[src]).bus
            v = lf.V[self.idx[bus]]
            s = complex(p, q) / base
            i = np.conj(s / v)
            E0.append(v + 1j * x * i)
            self.m_names.append(src)
            self.m_bus.append(bus)
            self.m_x.append(x)
            self.m_H.append(H)
            self.m_D.append(D)
            self.m_inf.append(inf)
        if not E0:
            raise PowerSystemError("no generators or utilities to model")
        self.E0 = np.array(E0)
        self.nm = len(E0)

    # --- network reduction -------------------------------------------------------------------
    def _reduced_y(self, fault=None, trip=()):
        ps, idx = self.ps, self.idx
        n, nm = len(idx), self.nm
        Ybr, rows = branch_admittances(ps)
        if trip:
            Ybr = np.zeros_like(Ybr)
            for br, f, t, yff, yft, ytf, ytt in rows:
                if br.name in trip:
                    continue
                Ybr[f, f] += yff
                Ybr[f, t] += yft
                Ybr[t, f] += ytf
                Ybr[t, t] += ytt
        Y = Ybr + np.diag(shunt_admittances(ps, idx))
        # constant-impedance representation of every load at the load-flow voltage
        base = ps.base_mva
        Sload = np.zeros(n, complex)
        for l in ps.loads.values():
            if l.in_service:
                Sload[idx[l.bus]] += complex(l.p_mw * (1 - l.zfrac), l.q_mvar * (1 - l.zfrac)) / base
        for m in ps.motors.values():
            if m.in_service:
                Sload[idx[m.bus]] += complex(m.p_mw, m.q_mvar) / base
        for g in ps.generators.values():
            if g.in_service and g.inverter_based:
                Sload[idx[g.bus]] -= complex(g.p_mw, g.q_mvar) / base      # an inverter source: constant impedance at the load-flow voltage
        v = self.lf.V
        Y = Y + np.diag(np.conj(Sload) / np.abs(v) ** 2)
        if fault is not None:
            Y[idx[fault.bus], idx[fault.bus]] += 1.0 / fault.zf
        big = np.zeros((n + nm, n + nm), complex)
        big[:n, :n] = Y
        for k in range(nm):
            y = 1.0 / (1j * self.m_x[k])
            b = idx[self.m_bus[k]]
            big[n + k, n + k] += y
            big[b, b] += y
            big[b, n + k] -= y
            big[n + k, b] -= y
        yaa, yab = big[:n, :n], big[:n, n:]
        yba, ybb = big[n:, :n], big[n:, n:]
        return ybb - yba @ np.linalg.solve(yaa, yab)

    def _pe(self, Yr, E):
        return np.real(E * np.conj(Yr @ E))

    # --- simulation ------------------------------------------------------------------------------
    def simulate(self, fault=None, t_end=3.0, dt=0.002, ws=None):
        ws = ws if ws is not None else 2 * math.pi * self.ps.freq
        Ypre = self._reduced_y()
        Yf = self._reduced_y(fault) if fault else Ypre
        Ypost = self._reduced_y(None, fault.trip) if fault and fault.t_clear is not None else Yf
        if fault and fault.t_clear is not None and not fault.trip:
            Ypost = Ypre
        mag = np.abs(self.E0)
        d = np.angle(self.E0)
        w = np.ones(self.nm)
        Pm = self._pe(Ypre, self.E0)                              # mechanical power = initial electrical power
        H = np.array(self.m_H)
        D = np.array(self.m_D)
        inf = np.array(self.m_inf)

        def deriv(delta, omega, Y):
            E = mag * np.exp(1j * delta)
            pe = self._pe(Y, E)
            dd = ws * (omega - 1.0)
            dw = (Pm - pe - D * (omega - 1.0)) / (2.0 * H)
            dd[inf], dw[inf] = 0.0, 0.0
            return dd, dw, pe

        steps = int(round(t_end / dt))
        T = np.zeros(steps + 1)
        A = np.zeros((steps + 1, self.nm))
        W = np.zeros((steps + 1, self.nm))
        P = np.zeros((steps + 1, self.nm))
        t = 0.0
        for k in range(steps + 1):
            if fault and t >= fault.t_on - 1e-12:
                Y = Yf if (fault.t_clear is None or t < fault.t_clear - 1e-12) else Ypost
            else:
                Y = Ypre
            dd1, dw1, pe = deriv(d, w, Y)
            T[k], A[k], W[k], P[k] = t, d, w, pe
            if k == steps:
                break
            # classical RK4 (the network configuration is held over a step; steps are aligned with events by dt)
            dd2, dw2, _ = deriv(d + 0.5 * dt * dd1, w + 0.5 * dt * dw1, Y)
            dd3, dw3, _ = deriv(d + 0.5 * dt * dd2, w + 0.5 * dt * dw2, Y)
            dd4, dw4, _ = deriv(d + dt * dd3, w + dt * dw3, Y)
            d = d + dt * (dd1 + 2 * dd2 + 2 * dd3 + dd4) / 6.0
            w = w + dt * (dw1 + 2 * dw2 + 2 * dw3 + dw4) / 6.0
            t = (k + 1) * dt
        fin = ~inf
        if inf.any():
            ref = A[:, np.nonzero(inf)[0][0]][:, None]
        else:
            coi = (A[:, fin] * H[fin]).sum(axis=1) / H[fin].sum()
            ref = coi[:, None]
        rel = np.degrees(A - ref)
        rel_fin = rel[:, fin]
        max_angle = float(np.abs(rel_fin).max())
        stable = bool(max_angle < 180.0)
        return StabilityRun(T, list(self.m_names), np.degrees(A), rel, W, P, stable, max_angle, float(np.abs(rel_fin).max()))

    def critical_clearing_time(self, fault, t_end=3.0, dt=0.002, resolution=0.002, t_limit=1.0):
        """Longest clearing time (s after ``t_on``) for which the system stays stable (bisection)."""
        def stable(t_c):
            f = Fault(fault.bus, fault.t_on, fault.t_on + t_c, fault.zf, fault.trip)
            return self.simulate(f, t_end=t_end, dt=dt).stable

        if not stable(dt):
            return 0.0
        if stable(t_limit):
            return math.inf
        lo, hi = dt, t_limit
        while hi - lo > resolution:
            mid = 0.5 * (lo + hi)
            if stable(mid):
                lo = mid
            else:
                hi = mid
        return lo
