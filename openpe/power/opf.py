"""Optimal power flow: least-cost dispatch with network limits, locational marginal prices, AC verification.

    from openpe.power import opf
    r = opf(ps, costs={"G1": (0, 20, 0.02), "G2": (0, 35, 0.01), "U": (0, 60, 0)})     # (a, b, c): a + b P + c P^2  ($/h, MW)
    r.dispatch, r.cost, r.lmp, r.flows, r.binding
    r = opf(ps, costs, method="ac")       # DC optimum, then AC load flow with loss compensation and a voltage / loading check

Formulation (``method="dc"``).  Decision variables are the generator and utility outputs P_g within [pmin, pmax].
The DC network (susceptance 1/x, lossless, flat voltage) gives branch flows linearly through the PTDF matrix, so the
problem is the convex quadratic programme

    minimise  sum_g (a + b P_g + c P_g^2)   subject to   sum P_g = sum P_d,   -F_l <= PTDF_l (P - P_d) <= F_l,

where F_l is the branch ``rating_mva``.  It is solved with an ADMM (operator-splitting) QP solver written for this
module (no external optimiser); the multipliers give the locational marginal prices  LMP_n = lambda + sum_l mu_l PTDF_ln.

``method="ac"`` is *not* a full AC-OPF: it runs the DC optimum, then iterates the demand with the AC losses of the load
flow (the loss share is added to the demand pro rata) until the dispatch stops changing, and reports voltage and loading
violations of the resulting AC solution.  It does not optimise voltages, reactive power or taps.
"""
import math
from dataclasses import dataclass, field

import numpy as np

from .loadflow import load_flow
from .system import PowerSystemError


def solve_qp(P, q, A, lo, hi, eq=None, rho=1.0, sigma=1e-6, alpha=1.6, max_iter=50000, tol=1e-7):
    """min 1/2 x'Px + q'x  s.t.  lo <= A x <= hi  (rows with lo == hi are equalities).  ADMM, dense.  Returns (x, y, iterations, residual)."""
    n, m = len(q), len(lo)
    rho_v = np.where(np.isclose(lo, hi), 1e3 * rho, rho)
    x = np.zeros(n)
    z = np.clip(np.zeros(m), lo, hi)
    y = np.zeros(m)
    K = P + sigma * np.eye(n) + A.T @ (rho_v[:, None] * A)
    Kinv = np.linalg.inv(K)
    res = math.inf
    for it in range(1, max_iter + 1):
        xt = Kinv @ (sigma * x - q + A.T @ (rho_v * z - y))
        zt = A @ xt
        x_new = alpha * xt + (1 - alpha) * x
        zr = alpha * zt + (1 - alpha) * z
        z_new = np.clip(zr + y / rho_v, lo, hi)
        y = y + rho_v * (zr - z_new)
        x, z = x_new, z_new
        if it % 25 == 0:
            r_p = np.max(np.abs(A @ x - z)) if m else 0.0
            r_d = np.max(np.abs(P @ x + q + A.T @ y))
            res = max(r_p, r_d / max(1.0, np.max(np.abs(q))))
            if r_p < tol * max(1.0, np.max(np.abs(z))) and r_d < tol * max(1.0, np.max(np.abs(q))) * 10:
                return x, y, it, res
    return x, y, max_iter, res


@dataclass
class OPFResult:
    method: str
    cost: float
    dispatch: dict
    lmp: dict
    flows: dict
    binding: list
    demand: float
    iterations: int
    converged: bool
    losses_mw: float = 0.0
    ac: object = None
    violations: list = field(default_factory=list)

    def to_text(self):
        lines = [f"{self.method.upper()} optimal power flow: cost {self.cost:.2f} $/h, demand {self.demand:.2f} MW"
                 + (f", AC losses {self.losses_mw:.3f} MW" if self.method == "ac" else "")
                 + ("" if self.converged else "  (QP NOT CONVERGED)"), "  dispatch (MW):"]
        lines += [f"    {n:<10}{p:10.3f}" for n, p in self.dispatch.items()]
        lines.append("  locational marginal prices ($/MWh):")
        lines += [f"    {n:<10}{v:10.3f}" for n, v in self.lmp.items()]
        if self.binding:
            lines.append("  binding limits: " + ", ".join(self.binding))
        for v in self.violations:
            lines.append(f"  VIOLATION: {v}")
        return "\n".join(lines)


def _network(ps):
    names = list(ps.buses)
    idx = {n: i for i, n in enumerate(names)}
    n = len(names)
    brs = [b for b in ps.branches.values() if b.in_service]
    B = np.zeros((n, n))
    for b in brs:
        if b.x == 0:
            raise PowerSystemError(f"branch {b.name} has zero reactance")
        w = 1.0 / (b.x * (b.tap if b.tap else 1.0))
        f, t = idx[b.frm], idx[b.to]
        B[f, f] += w
        B[t, t] += w
        B[f, t] -= w
        B[t, f] -= w
    slack = next((idx[u.bus] for u in ps.utilities.values() if u.in_service), None)
    if slack is None:
        slack = next((idx[b.name] for b in ps.buses.values() if b.kind == "slack"), 0)
    keep = [i for i in range(n) if i != slack]
    X = np.zeros((n, n))
    X[np.ix_(keep, keep)] = np.linalg.inv(B[np.ix_(keep, keep)])
    H = np.zeros((len(brs), n))
    for k, b in enumerate(brs):
        f, t = idx[b.frm], idx[b.to]
        H[k] = (X[f] - X[t]) / (b.x * (b.tap if b.tap else 1.0))          # per-unit flow per per-unit injection
    return names, idx, brs, H


def _dispatch_once(ps, units, demand_mw, bus_demand, H, brs, idx, tol):
    ng = len(units)
    P = np.diag([2.0 * u["c"] for u in units]) + 1e-9 * np.eye(ng)
    q = np.array([u["b"] for u in units], float)
    rows, lo, hi, tags = [np.ones(ng)], [demand_mw], [demand_mw], ["balance"]
    pd = bus_demand / ps.base_mva                                         # pu
    for k, br in enumerate(brs):
        if br.rating_mva:
            gcol = np.array([H[k, idx[u["bus"]]] for u in units]) / ps.base_mva * 1.0
            # flow_pu = sum_g H[k, bus_g] * Pg_pu - H[k] @ pd ; flow_MVA = flow_pu * base
            rows.append(np.array([H[k, idx[u["bus"]]] for u in units]))
            off = float(H[k] @ bus_demand)
            lo.append(-br.rating_mva + off)
            hi.append(br.rating_mva + off)
            tags.append(br.name)
            del gcol
    for g, u in enumerate(units):
        e = np.zeros(ng)
        e[g] = 1.0
        rows.append(e)
        lo.append(u["pmin"])
        hi.append(u["pmax"])
        tags.append(("limit", u["name"]))
    A = np.array(rows)
    x, y, it, res = solve_qp(P, q, A, np.array(lo), np.array(hi), tol=tol)
    return x, y, A, tags, it, res


def opf(ps, costs=None, method="dc", limits=None, utility_cost=(0.0, 60.0, 0.0), tol=1e-7, max_ac_iter=8, vlo=0.95, vhi=1.05):
    """Least-cost dispatch.  ``costs`` = {unit name: (a, b, c)}; units without an entry cost ``0 + 10 P`` ($/MWh) and utilities use
    ``utility_cost``.  ``limits`` = {unit name: (pmin, pmax)}; default 0 .. generator MVA (utilities 0 .. 1e4 MW)."""
    if method not in ("dc", "ac"):
        raise ValueError("method must be 'dc' or 'ac'")
    costs, limits = costs or {}, limits or {}
    units = []
    for g in ps.generators.values():
        if g.in_service and not g.inverter_based:
            a, b, c = costs.get(g.name, (0.0, 10.0, 0.0))
            lo_, hi_ = limits.get(g.name, (0.0, g.mva))
            units.append(dict(name=g.name, bus=g.bus, a=a, b=b, c=c, pmin=lo_, pmax=hi_))
    for u in ps.utilities.values():
        if u.in_service:
            a, b, c = costs.get(u.name, utility_cost)
            lo_, hi_ = limits.get(u.name, (0.0, 1e4))
            units.append(dict(name=u.name, bus=u.bus, a=a, b=b, c=c, pmin=lo_, pmax=hi_))
    if not units:
        raise PowerSystemError("no dispatchable generators or utilities")
    names, idx, brs, H = _network(ps)
    bus_d = np.zeros(len(names))
    for ld in ps.loads.values():
        if ld.in_service:
            bus_d[idx[ld.bus]] += ld.p_mw
    for m in ps.motors.values():
        if m.in_service:
            bus_d[idx[m.bus]] += m.p_mw
    fixed = np.zeros(len(names))                                           # inverter-based / PV plants: fixed injection
    for g in ps.generators.values():
        if g.in_service and g.inverter_based:
            fixed[idx[g.bus]] += g.p_mw
    net_d = bus_d - fixed
    demand = float(net_d.sum())
    losses, ac, it_ac = 0.0, None, 0
    scale = 1.0
    for it_ac in range(1, (max_ac_iter if method == "ac" else 1) + 1):
        bd = net_d * scale
        x, y, A, tags, it, res = _dispatch_once(ps, units, float(bd.sum()), bd, H, brs, idx, tol)
        if method == "dc":
            break
        c2 = ps.copy()
        for u, p in zip(units, x):
            if u["name"] in c2.generators:
                c2.generators[u["name"]].p_mw = float(p)
        try:
            ac = load_flow(c2, enforce_q_limits=False)
        except PowerSystemError:
            ac = None
            break
        new_losses = max(ac.total_loss[0], 0.0)
        if abs(new_losses - losses) < 1e-6:
            losses = new_losses
            break
        losses = new_losses
        scale = 1.0 + losses / max(float(net_d.sum()), 1e-9)
    dispatch = {u["name"]: float(p) for u, p in zip(units, x)}
    cost = sum(u["a"] + u["b"] * p + u["c"] * p * p for u, p in zip(units, x))
    # flows (MVA, + from -> to)
    inj = np.zeros(len(names))
    for u, p in zip(units, x):
        inj[idx[u["bus"]]] += p
    inj -= net_d * scale
    flows = {br.name: float(H[k] @ inj) for k, br in enumerate(brs)}
    # LMPs from the multipliers: lambda_n = -(y0 + sum_l y_l H_ln)
    lam0 = -y[0]
    lmp = {}
    flow_rows = [(i, t) for i, t in enumerate(tags) if isinstance(t, str) and t != "balance"]
    for n, i in idx.items():
        v = lam0
        for ri, t in flow_rows:
            k = next(j for j, b in enumerate(brs) if b.name == t)
            v -= y[ri] * H[k, i]
        lmp[n] = float(v)
    binding = []
    for i, t in enumerate(tags):
        if abs(y[i]) > 1e-4 and t != "balance":
            binding.append(t if isinstance(t, str) else f"{t[1]} at limit")
    viol = []
    if ac is not None:
        viol += [f"voltage at {b.name} = {b.vm:.3f} pu" for b in ac.buses if not (vlo <= b.vm <= vhi)]
        viol += [f"{b.name} loaded to {b.loading_pct:.0f} %" for b in ac.overloaded(100.0)]
    return OPFResult(method, float(cost), dispatch, lmp, flows, binding, float(net_d.sum() * scale), it, res < 1e-3,
                     losses, ac, viol)
