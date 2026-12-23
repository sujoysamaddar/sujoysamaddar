"""Contingency (N-1) analysis and voltage-stability (PV curve) studies.

    from openpe.power import contingency, pv_curve
    rep = contingency(ps)                         # every branch, generator and utility outage, one at a time
    print(rep.to_text()); rep.worst()             # ranked by severity; islanded / non-convergent cases flagged
    pv = pv_curve(ps, step=0.05)                  # scale all loads (and generation) until the load flow collapses
    pv.max_loading, pv.margin_pct, pv.critical_bus

Contingency analysis re-solves the AC load flow with one element out of service and lists voltage violations
(default 0.95 - 1.05 pu), branch overloads (against ``rating_mva``) and cases that do not converge (usually
voltage collapse or an islanded area).  The PV curve is a continuation in the load factor lambda: all loads are
multiplied by lambda, the generation follows by the slack and any dispatchable generators by ``gen_follows``;
the step shrinks near the nose so the maximum loadability is found to ``tol`` and the margin is reported against the base case.
"""
from dataclasses import dataclass, field

import numpy as np

from .loadflow import load_flow
from .system import PowerSystemError


@dataclass
class Outage:
    kind: str                     # "branch" | "generator" | "utility"
    name: str
    converged: bool
    violations_v: list = field(default_factory=list)        # (bus, vm)
    overloads: list = field(default_factory=list)            # (branch, loading %)
    islanded: bool = False
    note: str = ""

    @property
    def severity(self):
        if not self.converged:
            return 1e6
        s = sum(max(0.0, 0.95 - v, v - 1.05) * 100 for _, v in self.violations_v)
        s += sum(max(0.0, p - 100.0) for _, p in self.overloads)
        return s

    @property
    def secure(self):
        return self.converged and not self.violations_v and not self.overloads


@dataclass
class ContingencyReport:
    system: str
    outages: list
    base_ok: bool

    def worst(self, n=5):
        return sorted(self.outages, key=lambda o: -o.severity)[:n]

    @property
    def insecure(self):
        return [o for o in self.outages if not o.secure]

    def to_text(self):
        lines = [f"N-1 contingency analysis of {self.system}: {len(self.outages)} outages, "
                 f"{len(self.insecure)} insecure" + ("" if self.base_ok else "  (BASE CASE ALREADY HAS VIOLATIONS)")]
        for o in sorted(self.outages, key=lambda o: -o.severity):
            if o.secure:
                continue
            if not o.converged:
                lines.append(f"  {o.kind} {o.name}: NO SOLUTION ({o.note or 'collapse or island'})")
                continue
            parts = [f"{b} {v:.3f} pu" for b, v in o.violations_v] + [f"{b} {p:.0f} %" for b, p in o.overloads]
            lines.append(f"  {o.kind} {o.name}: " + ", ".join(parts))
        if not self.insecure:
            lines.append("  system is N-1 secure")
        return "\n".join(lines)


def _check(res, vlo, vhi, load_limit):
    v = [(b.name, b.vm) for b in res.buses if not (vlo <= b.vm <= vhi)]
    o = [(b.name, b.loading_pct) for b in res.overloaded(load_limit)]
    return v, o


def _connected(ps):
    """True when every bus is reachable from a source through in-service branches."""
    adj = {n: set() for n in ps.buses}
    for br in ps.branches.values():
        if br.in_service:
            adj[br.frm].add(br.to)
            adj[br.to].add(br.frm)
    src = [u.bus for u in ps.utilities.values() if u.in_service] + [g.bus for g in ps.generators.values() if g.in_service]
    seen, stack = set(), list(src)
    while stack:
        n = stack.pop()
        if n in seen:
            continue
        seen.add(n)
        stack.extend(adj[n] - seen)
    return len(seen) == len(ps.buses)


def contingency(ps, vlo=0.95, vhi=1.05, load_limit=100.0, generators=True, utilities=True, method="newton"):
    """Run an N-1 study: every in-service branch (and optionally generator / utility) is removed in turn."""
    base = load_flow(ps, method=method)
    if not base.converged:
        raise PowerSystemError("the base-case load flow does not converge")
    bv, bo = _check(base, vlo, vhi, load_limit)
    outages = []
    targets = [("branch", n) for n, b in ps.branches.items() if b.in_service]
    if generators:
        targets += [("generator", n) for n, g in ps.generators.items() if g.in_service]
    if utilities and len(ps.utilities) > 1:
        targets += [("utility", n) for n, u in ps.utilities.items() if u.in_service]
    for kind, name in targets:
        c = ps.copy()
        {"branch": c.branches, "generator": c.generators, "utility": c.utilities}[kind][name].in_service = False
        island = not _connected(c)
        try:
            r = load_flow(c, method=method)
        except PowerSystemError as exc:
            outages.append(Outage(kind, name, False, islanded=island, note=str(exc)[:60]))
            continue
        if not r.converged:
            outages.append(Outage(kind, name, False, islanded=island, note="islanded" if island else "diverged"))
            continue
        v, o = _check(r, vlo, vhi, load_limit)
        v = [x for x in v if x not in bv]
        o = [x for x in o if x[0] not in {n for n, _ in bo}]
        outages.append(Outage(kind, name, True, v, o, island))
    return ContingencyReport(ps.name, outages, not (bv or bo))


@dataclass
class PVCurve:
    lam: np.ndarray               # load multiplier
    v: dict                       # bus -> voltage array (pu)
    max_loading: float            # largest converged multiplier (nose estimate)
    margin_pct: float
    critical_bus: str
    base_load_mw: float

    @property
    def max_load_mw(self):
        return self.max_loading * self.base_load_mw

    def to_text(self):
        return (f"PV curve: base load {self.base_load_mw:.2f} MW, collapse near lambda = {self.max_loading:.3f} "
                f"({self.max_load_mw:.2f} MW), margin {self.margin_pct:.1f} %, weakest bus {self.critical_bus}")


def pv_curve(ps, step=0.05, tol=1e-3, lam_max=10.0, gen_follows=False, method="newton", source_impedance=True):
    """Increase all loads by a common factor until the load flow fails (utilities act behind their short-circuit impedance unless ``source_impedance=False``); bisection refines the last step.
    Voltage-stability margin = (lambda_max - 1) * 100 %.  ``gen_follows`` also scales generator dispatch."""
    def solve(lam):
        c = ps.copy()
        for ld in c.loads.values():
            ld.p_mw *= lam
            ld.q_mvar *= lam
        for m in c.motors.values():
            m.kw *= lam
        if gen_follows:
            for g in c.generators.values():
                g.p_mw *= lam
        try:
            r = load_flow(c, method=method, enforce_q_limits=True, source_impedance=source_impedance)
        except PowerSystemError:
            return None
        return r if r.converged and min(b.vm for b in r.buses) > 0.3 else None

    base = solve(1.0)
    if base is None:
        raise PowerSystemError("the base-case load flow does not converge")
    lams, volt = [1.0], {b.name: [b.vm] for b in base.buses}
    lam, good = 1.0, 1.0
    while lam < lam_max:
        nxt = lam + step
        r = solve(nxt)
        if r is None:
            lo, hi = good, nxt
            while hi - lo > tol:
                mid = 0.5 * (lo + hi)
                rm = solve(mid)
                if rm is None:
                    hi = mid
                else:
                    lo = mid
            good = lo
            rr = solve(good) or base
            for b in rr.buses:
                volt[b.name].append(b.vm)
            lams.append(good)
            break
        lam = good = nxt
        lams.append(lam)
        for b in r.buses:
            volt[b.name].append(b.vm)
    last = {k: v[-1] for k, v in volt.items()}
    crit = min(last, key=last.get)
    base_load = sum(l.p_mw for l in ps.loads.values()) + sum(m.p_mw for m in ps.motors.values())
    return PVCurve(np.array(lams), {k: np.array(v) for k, v in volt.items()}, good, 100.0 * (good - 1.0), crit, base_load)
