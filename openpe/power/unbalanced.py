"""Three-phase unbalanced load flow (phase coordinates, a-b-c).

    from openpe.power import unbalanced_load_flow
    r = unbalanced_load_flow(ps)             # loads may carry  phases=(0.5, 0.3, 0.2)
    r.voltages["B"]                          # complex phase voltages (pu) at bus B
    r.vuf("B"), r.zero_sequence_pct("B")     # voltage unbalance factors (%)
    r.branch_currents["L1"]                  # per-phase currents at the from end (pu)

Network model.  Every branch becomes a 3x3 phase-coordinate matrix built from its sequence impedances,
Zs = (Z0 + 2 Z1)/3 on the diagonal and Zm = (Z0 - Z1)/3 off the diagonal (Z2 = Z1, no phase transposition), with the
line charging split between the ends.  Z0 comes from ``r0``/``x0`` when given and is 3 Z1 for a line otherwise; for a
transformer it is Z1 unless set.  Utility and slack buses are ideal balanced sources (1 pu, 0 / -120 / +120 degrees);
generators are balanced constant-P/Q injections (their voltage set-points are not enforced); loads are constant power per
phase with the ``zfrac`` share as constant impedance; shunts are balanced.

Solution.  Current-injection fixed point  V_pq <- Ypq^-1 (I(V) - Yps Vs)  with one factorisation, which converges for
ordinary operating points (a voltage-collapse case reports ``converged=False``).

Not modelled: transformer winding connections and phase shifts (D-Y blocking of zero sequence), tap changers, single- and
two-phase laterals, line transposition, neutral conductors and earth return.  For balanced data the result equals the positive-sequence load flow.
"""
import math
from dataclasses import dataclass, field

import numpy as np

from .system import PowerSystemError

_A = np.exp(2j * math.pi / 3)
_FORT = np.array([[1, 1, 1], [1, _A, _A ** 2], [1, _A ** 2, _A]], complex) / 3.0       # abc -> 0,1,2


def _sym(zs, zm):
    return np.full((3, 3), zm, complex) + np.eye(3) * (zs - zm)


@dataclass
class UnbalancedResult:
    system: object
    converged: bool
    iterations: int
    mismatch: float
    buses: list
    voltages: dict = field(default_factory=dict)            # bus -> complex array(3), pu
    branch_currents: dict = field(default_factory=dict)     # branch -> complex array(3) at the from end, pu
    branch_loss_mw: dict = field(default_factory=dict)

    def seq(self, bus):
        return _FORT @ self.voltages[bus]

    def vuf(self, bus):
        """Negative-sequence voltage unbalance factor in percent."""
        v = self.seq(bus)
        return 100.0 * abs(v[2]) / max(abs(v[1]), 1e-12)

    def zero_sequence_pct(self, bus):
        v = self.seq(bus)
        return 100.0 * abs(v[0]) / max(abs(v[1]), 1e-12)

    def current_ka(self, branch):
        br = self.system.branches[branch]
        ib = self.system.ibase_ka(self.system.buses[br.frm].kv)
        return np.abs(self.branch_currents[branch]) * ib

    def to_text(self):
        lines = [f"Unbalanced load flow: {'converged' if self.converged else 'NOT CONVERGED'} in {self.iterations} iteration(s), "
                 f"max mismatch {self.mismatch:.2e} pu",
                 f"{'bus':<10}{'|Va|':>8}{'|Vb|':>8}{'|Vc|':>8}{'ang a':>9}{'ang b':>9}{'ang c':>9}{'VUF %':>8}{'V0 %':>8}"]
        for b in self.buses:
            v = self.voltages[b]
            ang = np.degrees(np.angle(v))
            lines.append(f"{b:<10}{abs(v[0]):8.4f}{abs(v[1]):8.4f}{abs(v[2]):8.4f}{ang[0]:9.2f}{ang[1]:9.2f}{ang[2]:9.2f}"
                         f"{self.vuf(b):8.3f}{self.zero_sequence_pct(b):8.3f}")
        lines += ["", f"{'branch':<10}{'|Ia| kA':>10}{'|Ib| kA':>10}{'|Ic| kA':>10}{'loss kW':>10}"]
        for n in self.branch_currents:
            ia = self.current_ka(n)
            lines.append(f"{n:<10}{ia[0]:10.4f}{ia[1]:10.4f}{ia[2]:10.4f}{1000 * self.branch_loss_mw[n]:10.2f}")
        return "\n".join(lines)


def _branch_blocks(ps, br):
    z1 = complex(br.r, br.x)
    if abs(z1) == 0:
        raise PowerSystemError(f"branch {br.name} has zero impedance")
    if br.kind == "line":
        r0 = br.r0 if br.r0 is not None else 3.0 * br.r
        x0 = br.x0 if br.x0 is not None else 3.0 * br.x
    else:
        r0 = br.r0 if br.r0 is not None else br.r
        x0 = br.x0 if br.x0 is not None else br.x
    z0 = complex(r0, x0)
    zabc = _sym((z0 + 2 * z1) / 3.0, (z0 - z1) / 3.0)
    ys = np.linalg.inv(zabc)
    y1c = 1j * br.b
    y0c = 0.6j * br.b
    ysh = _sym((y0c + 2 * y1c) / 3.0, (y0c - y1c) / 3.0)
    return ys, ysh


def unbalanced_load_flow(ps, tol=1e-9, max_iter=200):
    names = list(ps.buses)
    idx = {n: i for i, n in enumerate(names)}
    n = len(names)
    Y = np.zeros((3 * n, 3 * n), complex)
    for br in ps.branches.values():
        if not br.in_service:
            continue
        ys, ysh = _branch_blocks(ps, br)
        f, t = 3 * idx[br.frm], 3 * idx[br.to]
        Y[f:f + 3, f:f + 3] += ys + 0.5 * ysh
        Y[t:t + 3, t:t + 3] += ys + 0.5 * ysh
        Y[f:f + 3, t:t + 3] -= ys
        Y[t:t + 3, f:f + 3] -= ys
    for sh in ps.shunts.values():
        if sh.in_service:
            i = 3 * idx[sh.bus]
            Y[i:i + 3, i:i + 3] += np.eye(3) * (1j * sh.mvar / ps.base_mva)
    slack = {u.bus for u in ps.utilities.values() if u.in_service} | {b.name for b in ps.buses.values() if b.kind == "slack"}
    if not slack:
        raise PowerSystemError("the unbalanced load flow needs a utility or slack bus")
    S = np.zeros(3 * n, complex)                           # constant-power demand per phase (pu of base/3), + = consuming
    for ld in ps.loads.values():
        if not ld.in_service:
            continue
        sh = ld.phases or (1 / 3, 1 / 3, 1 / 3)
        s = complex(ld.p_mw, ld.q_mvar) / ps.base_mva
        i = 3 * idx[ld.bus]
        for k in range(3):
            sk = s * sh[k] * 3.0                          # per-phase pu is on base/3
            S[i + k] += sk * (1.0 - ld.zfrac)
            Y[i + k, i + k] += np.conj(sk * ld.zfrac)       # constant impedance at 1 pu
    for m in ps.motors.values():
        if m.in_service:
            i = 3 * idx[m.bus]
            S[i:i + 3] += complex(m.p_mw, m.q_mvar) / ps.base_mva
    for g in ps.generators.values():
        if g.in_service and g.bus not in slack:
            i = 3 * idx[g.bus]
            S[i:i + 3] -= complex(g.p_mw, g.q_mvar) / ps.base_mva
    s_idx = [3 * idx[b] + k for b in slack for k in range(3)]
    p_idx = [i for i in range(3 * n) if i not in set(s_idx)]
    vs = np.array([np.exp(-2j * math.pi * k / 3) for _ in slack for k in range(3)], complex)
    V = np.zeros(3 * n, complex)
    V[s_idx] = vs
    V[p_idx] = np.tile(np.array([1, _A ** 2, _A]), n)[p_idx]          # balanced flat start
    ok, it, err = True, 0, 0.0
    if p_idx:
        Ypp = Y[np.ix_(p_idx, p_idx)]
        Yps = Y[np.ix_(p_idx, s_idx)]
        lu = np.linalg.inv(Ypp)
        for it in range(1, max_iter + 1):
            I = -np.conj(S[p_idx] / V[p_idx])
            Vn = lu @ (I - Yps @ V[s_idx])
            err = float(np.max(np.abs(Vn - V[p_idx])))
            V[p_idx] = Vn
            if err < tol:
                break
        else:
            ok = False
        if np.min(np.abs(V[p_idx])) < 0.3:
            ok = False
    volts = {nm: V[3 * i:3 * i + 3].copy() for nm, i in idx.items()}
    cur, loss = {}, {}
    for br in ps.branches.values():
        if not br.in_service:
            continue
        ys, ysh = _branch_blocks(ps, br)
        vf, vt = volts[br.frm], volts[br.to]
        i_f = ys @ (vf - vt) + 0.5 * ysh @ vf
        i_t = ys @ (vt - vf) + 0.5 * ysh @ vt
        cur[br.name] = i_f
        loss[br.name] = float(np.real(np.sum(vf * np.conj(i_f)) + np.sum(vt * np.conj(i_t)))) * ps.base_mva / 3.0
    return UnbalancedResult(ps, ok, it, err, names, volts, cur, loss)
