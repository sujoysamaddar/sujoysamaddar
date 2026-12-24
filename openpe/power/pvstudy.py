"""Distribution studies for solar plants: hosting capacity and the hourly effect of a PV profile on a feeder.

    hc = hosting_capacity(ps, "LV", step_mw=0.1, vmax=1.05)      # how much PV the bus can take before a limit is violated
    print(hc.to_text())
    day = pv_day_study(ps, "LV", pv_kw_hourly=result.hourly["p_grid"][day_slice], load_scale=hourly_load_factor)
"""
from dataclasses import dataclass, field

import numpy as np

from .loadflow import load_flow
from .shortcircuit import ShortCircuit
from .system import PowerSystemError


@dataclass
class HostingCapacity:
    bus: str
    limit_mw: float
    limiting: str                      # what ended the search
    steps: list = field(default_factory=list)        # (mw, max voltage pu, max branch loading %, reverse flow MW at the source)
    fault_ka_before: float | None = None
    fault_ka_after: float | None = None

    def to_text(self):
        out = [f"hosting capacity of {self.bus}: {self.limit_mw:.2f} MW ({self.limiting})",
               f"{'PV (MW)':>9}{'max V (pu)':>12}{'max loading %':>15}{'export to source MW':>22}"]
        for mw, v, ld, rev in self.steps:
            out.append(f"{mw:>9.2f}{v:>12.4f}{ld:>15.1f}{rev:>22.3f}")
        if self.fault_ka_before is not None:
            out.append(f"three-phase fault current at {self.bus}: {self.fault_ka_before:.2f} kA without PV, {self.fault_ka_after:.2f} kA with it at the limit")
        return "\n".join(out)


def _with_pv(ps, bus, mw, pf, fault_pu):
    p2 = ps.copy()
    if mw > 0:
        p2.add_pv("_PV", bus, mw, pf=pf, fault_pu=fault_pu)
    return p2


def hosting_capacity(ps, bus, step_mw=0.1, max_mw=None, vmax=1.05, loading_max=100.0, allow_reverse=True, pf=1.0, fault_pu=1.2):
    """Increase a PV plant at ``bus`` until the voltage exceeds ``vmax``, a branch exceeds ``loading_max`` % of its rating, or (with
    ``allow_reverse=False``) power flows back into the source.  Returns a HostingCapacity."""
    ps.validate()
    max_mw = max_mw or 10.0 * max(sum(l.p_mw for l in ps.loads.values()) + sum(m.p_mw for m in ps.motors.values()), 1.0)
    steps, last_ok, why = [], 0.0, "search limit reached"
    mw = 0.0
    while mw <= max_mw + 1e-9:
        lf = load_flow(_with_pv(ps, bus, mw, pf, fault_pu))
        if not lf.converged:
            why = "load flow did not converge"
            break
        vmx = max(b.vm for b in lf.buses)
        ld = max([b.loading_pct for b in lf.branches if b.loading_pct is not None] or [0.0])
        src = lf.generation
        rev = -sum(p for n, (p, q) in src.items() if n in ps.utilities)
        steps.append((mw, vmx, ld, max(rev, 0.0) if rev > 0 else 0.0))
        bad = None
        if vmx > vmax:
            bad = f"voltage above {vmax:g} pu"
        elif ld > loading_max:
            bad = f"a branch above {loading_max:g} % loading"
        elif not allow_reverse and rev > 1e-6:
            bad = "reverse power flow into the source"
        if bad:
            why = bad
            break
        last_ok = mw
        mw += step_mw
    hc = HostingCapacity(bus, last_ok, why, steps)
    try:
        hc.fault_ka_before = ShortCircuit(ps).fault(bus, "3ph").i_ka
        hc.fault_ka_after = ShortCircuit(_with_pv(ps, bus, last_ok, pf, fault_pu)).fault(bus, "3ph").i_ka
    except PowerSystemError:
        pass
    return hc


def pv_day_study(ps, bus, pv_mw, load_scale=None, pf=1.0):
    """Hour-by-hour load flow with a PV output profile (MW per hour) and an optional load multiplier per hour.  Returns arrays: voltage at
    ``bus`` (pu), the highest voltage anywhere, the largest branch loading (%), the system losses (MW) and the net import from the sources (MW)."""
    pv_mw = np.asarray(pv_mw, float)
    n = len(pv_mw)
    scale = np.ones(n) if load_scale is None else np.asarray(load_scale, float)
    out = {k: np.zeros(n) for k in ("v_bus", "v_max", "loading", "loss_mw", "import_mw")}
    base_loads = {k: (l.p_mw, l.q_mvar) for k, l in ps.loads.items()}
    for h in range(n):
        p2 = ps.copy()
        for k, (p, q) in base_loads.items():
            p2.loads[k].p_mw, p2.loads[k].q_mvar = p * scale[h], q * scale[h]
        if pv_mw[h] > 1e-9:
            p2.add_pv("_PV", bus, float(pv_mw[h]), pf=pf)
        lf = load_flow(p2)
        out["v_bus"][h] = lf.bus(bus).vm
        out["v_max"][h] = max(b.vm for b in lf.buses)
        out["loading"][h] = max([b.loading_pct for b in lf.branches if b.loading_pct is not None] or [0.0])
        out["loss_mw"][h] = lf.total_loss[0]
        out["import_mw"][h] = sum(p for nme, (p, q) in lf.generation.items() if nme in ps.utilities)
    return out
