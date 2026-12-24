"""AC load flow: Newton-Raphson (default), Gauss-Seidel and fast-decoupled (XB).

    res = load_flow(ps)                    # LoadFlowResult
    print(res.to_text())                   # bus voltages, generation, branch flows, losses
    res.bus("MV").vm, res.branch("T1").loading_pct

Slack buses (utilities, or generators with slack=True) hold voltage and angle,
generator buses with a voltage set-point are PV buses (with optional Q limits),
everything else is PQ.  Loads may be constant power or partly constant impedance
(``zfrac``); motors are constant power at their operating point; shunts and
filters supply their Mvar at 1 pu (scaled by V^2).
"""
import math
from dataclasses import dataclass, field

import numpy as np

from .system import PowerSystemError


@dataclass
class BusResult:
    name: str
    kv: float
    kind: str
    vm: float            # pu
    va: float            # degrees
    p_gen: float = 0.0   # MW
    q_gen: float = 0.0   # Mvar
    p_load: float = 0.0
    q_load: float = 0.0
    q_shunt: float = 0.0  # Mvar supplied by shunts / filters (+ = capacitive)

    @property
    def v_kv(self):
        return self.vm * self.kv


@dataclass
class BranchResult:
    name: str
    kind: str
    frm: str
    to: str
    p_from: float
    q_from: float
    p_to: float
    q_to: float
    i_ka: float
    loading_pct: float | None = None

    @property
    def loss_mw(self):
        return self.p_from + self.p_to

    @property
    def loss_mvar(self):
        return self.q_from + self.q_to

    @property
    def s_from(self):
        return math.hypot(self.p_from, self.q_from)


@dataclass
class LoadFlowResult:
    system: object
    method: str
    converged: bool
    iterations: int
    mismatch: float
    buses: list = field(default_factory=list)
    branches: list = field(default_factory=list)
    generation: dict = field(default_factory=dict)     # source name -> (MW, Mvar)
    q_limited: list = field(default_factory=list)      # generator buses switched PV -> PQ
    V: np.ndarray | None = None                                # complex bus voltages (pu), in bus order

    def bus(self, name):
        for b in self.buses:
            if b.name == name:
                return b
        raise KeyError(name)

    def branch(self, name):
        for b in self.branches:
            if b.name == name:
                return b
        raise KeyError(name)

    @property
    def total_gen(self):
        return sum(b.p_gen for b in self.buses), sum(b.q_gen for b in self.buses)

    @property
    def total_load(self):
        return sum(b.p_load for b in self.buses), sum(b.q_load for b in self.buses)

    @property
    def total_loss(self):
        return sum(b.loss_mw for b in self.branches), sum(b.loss_mvar for b in self.branches)

    def overloaded(self, limit_pct=100.0):
        return [b for b in self.branches if b.loading_pct is not None and b.loading_pct > limit_pct]

    def voltage_violations(self, lo=0.95, hi=1.05):
        return [b for b in self.buses if not (lo <= b.vm <= hi)]

    def to_dict(self):
        return {"converged": self.converged, "iterations": self.iterations, "method": self.method,
                "buses": [{"name": b.name, "kv": b.kv, "vm": b.vm, "va": b.va, "v_kv": b.v_kv, "p_gen": b.p_gen,
                           "q_gen": b.q_gen, "p_load": b.p_load, "q_load": b.q_load} for b in self.buses],
                "branches": [{"name": b.name, "from": b.frm, "to": b.to, "p_from": b.p_from, "q_from": b.q_from,
                              "loss_mw": b.loss_mw, "i_ka": b.i_ka, "loading_pct": b.loading_pct} for b in self.branches],
                "total_gen": self.total_gen, "total_load": self.total_load, "total_loss": self.total_loss}

    def to_text(self):
        pg, qg = self.total_gen
        pl, ql = self.total_load
        lp, lq = self.total_loss
        out = [f"Load flow ({self.method}): {'converged' if self.converged else 'NOT CONVERGED'} in {self.iterations} "
               f"iteration(s), max mismatch {self.mismatch:.2e} pu",
               f"{'bus':<10}{'kV':>8}{'V (pu)':>9}{'angle':>9}{'V (kV)':>9}{'Pgen':>9}{'Qgen':>9}{'Pload':>9}{'Qload':>9}"]
        for b in self.buses:
            flag = "  *" if not (0.95 <= b.vm <= 1.05) else ""
            out.append(f"{b.name:<10}{b.kv:8.3f}{b.vm:9.4f}{b.va:9.3f}{b.v_kv:9.3f}{b.p_gen:9.3f}{b.q_gen:9.3f}"
                       f"{b.p_load:9.3f}{b.q_load:9.3f}{flag}")
        out += ["", f"{'branch':<10}{'from':<9}{'to':<9}{'P (MW)':>9}{'Q (Mvar)':>10}{'I (kA)':>9}{'loading %':>11}{'loss kW':>10}"]
        for b in self.branches:
            load = f"{b.loading_pct:11.1f}" if b.loading_pct is not None else f"{'-':>11}"
            flag = "  OVERLOAD" if b.loading_pct is not None and b.loading_pct > 100 else ""
            out.append(f"{b.name:<10}{b.frm:<9}{b.to:<9}{b.p_from:9.3f}{b.q_from:10.3f}{b.i_ka:9.3f}{load}{1000 * b.loss_mw:10.2f}{flag}")
        out += ["", f"Generation {pg:.3f} MW {qg:.3f} Mvar | Load {pl:.3f} MW {ql:.3f} Mvar | Losses {lp * 1000:.2f} kW {lq:.3f} Mvar",
                "(*) voltage outside 0.95 - 1.05 pu"]
        return "\n".join(out)


# ---------------------------------------------------------------------------------------------
def branch_admittances(ps):
    """Full-network Ybus (branches only, with taps and charging) plus per-branch pi-model entries."""
    idx = ps.index()
    n = len(idx)
    Y = np.zeros((n, n), complex)
    rows = []
    for br in ps.branches.values():
        if not br.in_service:
            continue
        f, t = idx[br.frm], idx[br.to]
        z = complex(br.r, br.x)
        if abs(z) == 0:
            raise PowerSystemError(f"branch {br.name} has zero impedance")
        ys = 1.0 / z
        tap = br.tap * np.exp(1j * math.radians(br.shift))
        ytt = ys + 0.5j * br.b
        yff = ytt / (tap * np.conj(tap))
        yft = -ys / np.conj(tap)
        ytf = -ys / tap
        Y[f, f] += yff
        Y[f, t] += yft
        Y[t, f] += ytf
        Y[t, t] += ytt
        rows.append((br, f, t, yff, yft, ytf, ytt))
    return Y, rows


def shunt_admittances(ps, idx=None):
    """Bus shunt admittance (pu): capacitors / reactors, filters at fundamental, constant-impedance loads."""
    idx = idx or ps.index()
    ysh = np.zeros(len(idx), complex)
    base = ps.base_mva
    for s in ps.shunts.values():
        if s.in_service:
            ysh[idx[s.bus]] += 1j * s.mvar / base
    for f in ps.filters.values():
        if f.in_service:
            ysh[idx[f.bus]] += 1j * f.mvar / base
    for l in ps.loads.values():
        if l.in_service and l.zfrac:
            ysh[idx[l.bus]] += l.zfrac * complex(l.p_mw, -l.q_mvar) / base
    return ysh


def constant_power_loads(ps, idx):
    """Constant-power part of loads and motors per bus (MW, Mvar)."""
    p, q = np.zeros(len(idx)), np.zeros(len(idx))
    for l in ps.loads.values():
        if l.in_service:
            p[idx[l.bus]] += l.p_mw * (1 - l.zfrac)
            q[idx[l.bus]] += l.q_mvar * (1 - l.zfrac)
    for m in ps.motors.values():
        if m.in_service:
            p[idx[m.bus]] += m.p_mw
            q[idx[m.bus]] += m.q_mvar
    return p, q


def _dsbus_dv(Y, V):
    Ibus = Y @ V
    diagV, diagI = np.diag(V), np.diag(Ibus)
    diagVn = np.diag(V / np.abs(V))
    dS_dVm = diagV @ np.conj(Y @ diagVn) + np.conj(diagI) @ diagVn
    dS_dVa = 1j * diagV @ np.conj(diagI - Y @ diagV)
    return dS_dVm, dS_dVa


def _newton(Y, Sbus, V0, pv, pq, tol, maxit):
    V = V0.copy()
    Va, Vm = np.angle(V), np.abs(V)
    pvpq = np.r_[pv, pq].astype(int)
    npvpq, npq = len(pvpq), len(pq)
    err = np.inf
    for it in range(maxit + 1):
        mis = V * np.conj(Y @ V) - Sbus
        F = np.r_[mis[pvpq].real, mis[pq].imag]
        err = float(np.abs(F).max()) if len(F) else 0.0
        if err < tol:
            return V, True, it, err
        if it == maxit:
            break
        dVm, dVa = _dsbus_dv(Y, V)
        J = np.block([[dVa[np.ix_(pvpq, pvpq)].real, dVm[np.ix_(pvpq, pq)].real],
                      [dVa[np.ix_(pq, pvpq)].imag, dVm[np.ix_(pq, pq)].imag]]) if npq else dVa[np.ix_(pvpq, pvpq)].real
        try:
            dx = np.linalg.solve(J, -F)
        except np.linalg.LinAlgError:
            break
        Va[pvpq] += dx[:npvpq]
        if npq:
            Vm[pq] += dx[npvpq:]
        V = Vm * np.exp(1j * Va)
    return V, False, maxit, err


def _gauss_seidel(Y, Sbus, V0, pv, pq, tol, maxit):
    V = V0.copy()
    others = list(pv) + list(pq)
    vset = np.abs(V0)
    err = np.inf
    for it in range(1, maxit + 1):
        for i in sorted(others):
            S = Sbus[i]
            if i in pv:
                q = -np.imag(np.conj(V[i]) * (Y[i] @ V))
                S = complex(Sbus[i].real, q)
            sumyv = Y[i] @ V - Y[i, i] * V[i]
            vi = (np.conj(S) / np.conj(V[i]) - sumyv) / Y[i, i]
            V[i] = vset[i] * vi / abs(vi) if i in pv else vi
        mis = V * np.conj(Y @ V) - Sbus
        pvpq = np.r_[pv, pq].astype(int)
        err = float(np.abs(np.r_[mis[pvpq].real, mis[pq].imag]).max())
        if err < tol:
            return V, True, it, err
    return V, False, maxit, err


def _fast_decoupled(Y, Sbus, V0, pv, pq, tol, maxit, branch_rows):
    n = len(V0)
    pvpq = np.r_[pv, pq].astype(int)
    Bp = np.zeros((n, n))
    for br, f, t, *_ in branch_rows:
        b = -1.0 / br.x if br.x else 0.0
        Bp[f, f] -= b
        Bp[t, t] -= b
        Bp[f, t] += b
        Bp[t, f] += b
    Bpp = -Y.imag
    B1 = Bp[np.ix_(pvpq, pvpq)]
    B2 = Bpp[np.ix_(pq, pq)] if len(pq) else None
    V = V0.copy()
    Va, Vm = np.angle(V), np.abs(V)
    err = np.inf
    for it in range(1, maxit + 1):
        mis = V * np.conj(Y @ V) - Sbus
        dP = mis[pvpq].real / Vm[pvpq]
        dVa = np.linalg.solve(B1, -dP)
        Va[pvpq] += dVa
        V = Vm * np.exp(1j * Va)
        if len(pq):
            mis = V * np.conj(Y @ V) - Sbus
            dQ = mis[pq].imag / Vm[pq]
            Vm[pq] += np.linalg.solve(B2, -dQ)
            V = Vm * np.exp(1j * Va)
        mis = V * np.conj(Y @ V) - Sbus
        err = float(np.abs(np.r_[mis[pvpq].real, mis[pq].imag]).max())
        if err < tol:
            return V, True, it, err
    return V, False, maxit, err


def load_flow(ps, method="newton", tol=1e-8, max_iter=None, enforce_q_limits=True, source_impedance=False):
    """Solve the load flow of ``ps``.  method: 'newton', 'gauss-seidel' or 'fast-decoupled'.

    By default a utility is an ideal voltage source (swing bus) at its bus, as in most load-flow programs.
    With ``source_impedance=True`` it sits behind its short-circuit impedance (from ``mva_sc`` and ``xr``),
    so the voltage at its bus droops with the load - what motor-starting and voltage-regulation studies need."""
    if source_impedance and any(u.in_service for u in ps.utilities.values()):
        return _load_flow_behind_source_impedance(ps, method, tol, max_iter, enforce_q_limits)
    ps.validate()
    if method not in ("newton", "gauss-seidel", "fast-decoupled"):
        raise PowerSystemError("method must be 'newton', 'gauss-seidel' or 'fast-decoupled'")
    idx = ps.index()
    n = len(idx)
    names = list(idx)
    base = ps.base_mva
    Ybr, rows = branch_admittances(ps)
    ysh = shunt_admittances(ps, idx)
    Y = Ybr + np.diag(ysh)

    kinds = [ps.buses[nm].kind for nm in names]
    # a bus with an in-service generator holding a voltage set-point is PV
    for g in ps.generators.values():
        if g.in_service and g.vset is not None and kinds[idx[g.bus]] == "pq":
            kinds[idx[g.bus]] = "pv"
    V0 = np.array([ps.buses[nm].vm * np.exp(1j * math.radians(ps.buses[nm].va)) for nm in names], complex)
    for g in ps.generators.values():
        if g.in_service and g.vset is not None and kinds[idx[g.bus]] == "pv":
            V0[idx[g.bus]] = g.vset * np.exp(1j * np.angle(V0[idx[g.bus]]))
    for u in ps.utilities.values():
        if u.in_service:
            V0[idx[u.bus]] = u.vset * np.exp(1j * np.angle(V0[idx[u.bus]]))

    # specified constant-power injections (MW/Mvar generation minus load)
    Sspec = np.zeros(n, complex)
    for nm in names:
        p, q = ps.bus_injection(nm)
        Sspec[idx[nm]] = complex(p, q) / base

    limited = []
    q_fixed = {}
    p_const, q_const = constant_power_loads(ps, idx)
    method_used = method
    for _outer in range(12):
        pv = [i for i in range(n) if kinds[i] == "pv"]
        pq = [i for i in range(n) if kinds[i] == "pq"]
        S = Sspec.copy()
        for i, q in q_fixed.items():
            S[i] = complex(S[i].real, q)
        if method == "newton":
            V, ok, it, err = _newton(Y, S, V0, np.array(pv, int), np.array(pq, int), tol, max_iter or 40)
        elif method == "gauss-seidel":
            V, ok, it, err = _gauss_seidel(Y, S, V0, pv, pq, max(tol, 1e-7), max_iter or 20000)
        else:
            V, ok, it, err = _fast_decoupled(Y, S, V0, np.array(pv, int), np.array(pq, int), max(tol, 1e-7),
                                             max_iter or 500, rows)
        # generator Q limits: switch violating PV buses to PQ at the limit
        if not (enforce_q_limits and ok and pv):
            break
        Scalc = V * np.conj(Y @ V)
        changed = False
        for i in pv:
            nm = names[i]
            gens = [g for g in ps.generators.values() if g.bus == nm and g.in_service]
            if not gens or any(g.qmax is None and g.qmin is None for g in gens):
                continue
            q_gen = Scalc[i].imag * base + q_const[i]           # Mvar the generators must supply
            qmax = sum((g.qmax if g.qmax is not None else 1e9) for g in gens)
            qmin = sum((g.qmin if g.qmin is not None else -1e9) for g in gens)
            if q_gen > qmax + 1e-6 or q_gen < qmin - 1e-6:
                lim = qmax if q_gen > qmax else qmin
                kinds[i] = "pq"
                q_fixed[i] = (lim - q_const[i]) / base               # net injection with the generators at their limit
                limited.append(nm)
                changed = True
        if not changed:
            break
        V0 = V

    return _build_result(ps, method_used, ok, it, err, V, kinds, rows, Y, ysh, idx, names, limited)


def _load_flow_behind_source_impedance(ps, method, tol, max_iter, enforce_q_limits):
    ps2 = ps.copy()
    virtual = []
    for u in list(ps2.utilities.values()):
        if not u.in_service:
            continue
        vb, vl = f"{u.name}@src", f"{u.name}@z"
        zmag = ps.base_mva / u.mva_sc
        r = zmag / math.sqrt(1 + u.xr ** 2)
        ps2.add_bus(vb, ps2.buses[u.bus].kv, kind="slack", vm=u.vset)
        ps2.add_line(vl, vb, u.bus, r=r, x=r * u.xr, unit="pu")
        if ps2.buses[u.bus].kind == "slack":
            ps2.buses[u.bus].kind = "pq"
        del ps2.utilities[u.name]
        virtual.append((u, vb, vl))
    res = load_flow(ps2, method, tol, max_iter, enforce_q_limits)
    names2 = list(ps2.index())
    keep = [i for i, nm in enumerate(names2) if nm in ps.buses]
    for u, vb, vl in virtual:
        lr = res.branch(vl)
        res.generation[u.name] = (lr.p_from, lr.q_from)
        b = res.bus(u.bus)
        b.p_gen += lr.p_from
        b.q_gen += lr.q_from
        b.kind = "slack"
    res.buses = [b for b in res.buses if b.name in ps.buses]
    res.branches = [b for b in res.branches if b.name in ps.branches]
    res.V = res.V[keep]
    res.system = ps
    return res


def _build_result(ps, method, ok, it, err, V, kinds, rows, Y, ysh, idx, names, limited):
    base = ps.base_mva
    n = len(names)
    Scalc = V * np.conj(Y @ V)                    # net power leaving each bus into branches/shunts/Z-loads (pu)
    res = LoadFlowResult(ps, method, bool(ok), int(it), float(err), V=V, q_limited=limited)
    # loads: constant-power part + constant-impedance part at the actual voltage
    p_const_load, q_const_load = constant_power_loads(ps, idx)
    p_load, q_load = p_const_load.copy(), q_const_load.copy()
    for l in ps.loads.values():
        if l.in_service and l.zfrac:
            i = idx[l.bus]
            vm2 = abs(V[i]) ** 2
            p_load[i] += l.p_mw * l.zfrac * vm2
            q_load[i] += l.q_mvar * l.zfrac * vm2
    q_sh = np.zeros(n)
    for s in list(ps.shunts.values()) + list(ps.filters.values()):
        if s.in_service:
            q_sh[idx[s.bus]] += s.mvar * abs(V[idx[s.bus]]) ** 2
    for i, nm in enumerate(names):
        b = ps.buses[nm]
        # generation = what the bus sends into the network/shunts + the constant-power load it also serves
        pg = Scalc[i].real * base + p_const_load[i]
        qg = Scalc[i].imag * base + q_const_load[i]
        res.buses.append(BusResult(nm, b.kv, kinds[i],
                                   float(abs(V[i])), float(math.degrees(np.angle(V[i]))),
                                   float(pg), float(qg), float(p_load[i]), float(q_load[i]), float(q_sh[i])))
    # branches
    for br, f, t, yff, yft, ytf, ytt in rows:
        If = yff * V[f] + yft * V[t]
        It = ytf * V[f] + ytt * V[t]
        Sf = V[f] * np.conj(If) * base
        St = V[t] * np.conj(It) * base
        kv_f, kv_t = ps.buses[br.frm].kv, ps.buses[br.to].kv
        i_ka = max(abs(If) * ps.ibase_ka(kv_f), abs(It) * ps.ibase_ka(kv_t))
        loading = 100.0 * max(abs(Sf), abs(St)) / br.rating_mva if br.rating_mva else None
        res.branches.append(BranchResult(br.name, br.kind, br.frm, br.to, float(Sf.real), float(Sf.imag),
                                         float(St.real), float(St.imag), float(i_ka), loading))
    # per-source dispatch
    for nm in names:
        bres = res.bus(nm)
        sources = [("u", u) for u in ps.utilities.values() if u.bus == nm and u.in_service] + \
                  [("g", g) for g in ps.generators.values() if g.bus == nm and g.in_service]
        if not sources:
            continue
        fixed_p = sum(g.p_mw for k, g in sources if k == "g" and ps.buses[nm].kind != "slack")
        rest_p = bres.p_gen - fixed_p
        slack_srcs = [s for s in sources if s[0] == "u" or (ps.buses[nm].kind == "slack")]
        wsum = sum((getattr(s, "mva_sc", None) or getattr(s, "mva", 1.0)) for _, s in sources)
        for k, s in sources:
            w = (getattr(s, "mva_sc", None) or getattr(s, "mva", 1.0)) / wsum
            if k == "g" and ps.buses[nm].kind != "slack":
                p = s.p_mw
            else:
                share = [x for x in slack_srcs]
                p = rest_p / max(1, len(share)) if share else s.p_mw
            res.generation[s.name] = (float(p), float(bres.q_gen * w))
    return res
