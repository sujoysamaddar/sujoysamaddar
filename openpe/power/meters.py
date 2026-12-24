"""Current meters in a line: complex line current from a load-flow solution.

    lc = line_current(ps, lf, "FEED")            # current at the 'from' end (and the 'to' end)
    print(lc.to_text())

For a line or transformer the current is computed from the pi-model with the solved bus voltages, so
its magnitude, angle, loading (% of rating) and direction are all consistent with the load flow.  With a
``fault=BUS`` the three-phase fault current at that bus that flows through the line is added.

In a ``.psys`` file:   ``meter AM1 line=FEED [fault=MV]``  (reported by ``run_case``).
"""
import math
from dataclasses import dataclass, field

import numpy as np

from .loadflow import branch_admittances
from .system import PowerSystemError, SQRT3


@dataclass
class LineCurrent:
    name: str                  # meter name
    branch: str                # line / transformer measured
    frm: str
    to: str
    kv_from: float
    kv_to: float
    i_from_a: float            # magnitude at the 'from' end (A)
    angle_from_deg: float      # angle of the 'from' end current (deg, vs bus voltage reference)
    i_to_a: float              # magnitude at the 'to' end (A)
    angle_to_deg: float
    p_from_mw: float           # power flowing into the line at the 'from' end
    q_from_mvar: float
    rating_a: float | None = None     # rated current on the 'from' side (A)
    loading_pct: float | None = None
    fault_a: float | None = None      # share of the fault current at `fault_bus` through this line (A, from side)
    fault_bus: str | None = None
    warnings: list = field(default_factory=list)

    def to_text(self):
        rows = [f"current meter {self.name} on {self.branch} ({self.frm} -> {self.to})",
                f"  from end  {self.i_from_a:10.1f} A  {self.angle_from_deg:8.2f} deg   ({self.kv_from:g} kV)",
                f"  to end    {self.i_to_a:10.1f} A  {self.angle_to_deg:8.2f} deg   ({self.kv_to:g} kV)",
                f"  power in  {self.p_from_mw:10.3f} MW  {self.q_from_mvar:8.3f} Mvar"]
        if self.rating_a:
            flag = "  OVERLOAD" if self.loading_pct and self.loading_pct > 100 else ""
            rows.append(f"  rating    {self.rating_a:10.1f} A   loading {self.loading_pct:.1f} %{flag}")
        if self.fault_a is not None:
            rows.append(f"  share of the 3-phase fault at {self.fault_bus}: {self.fault_a:.0f} A")
        rows += [f"  ! {w}" for w in self.warnings]
        return "\n".join(rows)


def line_current(ps, lf, branch, name=None, fault=None, sc=None):
    """Current meter on ``branch`` (a line or transformer name) for the load-flow result ``lf``.
    ``fault`` = bus name: also report the share of its three-phase fault current through the branch
    (needs ``sc``, a ShortCircuit, or builds one)."""
    if not lf.converged:
        raise PowerSystemError("the load flow did not converge: no line current")
    if branch not in ps.branches:
        raise PowerSystemError(f"unknown line or transformer {branch!r}")
    br = ps.branches[branch]
    if not br.in_service:
        raise PowerSystemError(f"{branch} is out of service")
    _, rows = branch_admittances(ps)
    entry = next(r for r in rows if r[0].name == branch)
    _, f, t, yff, yft, ytf, ytt = entry
    vf, vt = lf.V[f], lf.V[t]
    i_f = yff * vf + yft * vt                              # pu on the system base, leaving the 'from' bus
    i_t = ytf * vf + ytt * vt
    kv_f, kv_t = ps.buses[br.frm].kv, ps.buses[br.to].kv
    a_f = ps.base_mva * 1e6 / (SQRT3 * kv_f * 1e3)         # A per pu of current
    a_t = ps.base_mva * 1e6 / (SQRT3 * kv_t * 1e3)
    s_in = vf * np.conj(i_f) * ps.base_mva                 # MVA into the line at the from end
    rating = None
    loading = None
    warn = []
    if br.rating_mva:
        rating = br.rating_mva * 1e6 / (SQRT3 * kv_f * 1e3)
        loading = 100.0 * abs(i_f) * a_f / rating
    elif br.kind == "line":
        warn.append("no rating_a / rating_mva given: loading not computed")
    fault_a = None
    if fault is not None:
        from .shortcircuit import ShortCircuit
        sc = sc or ShortCircuit(ps)
        det = sc.detail(fault)
        # detail() reports the branch current in kA at its 'from' side
        fault_a = det.branch_ka.get(branch, 0.0) * 1000.0
    return LineCurrent(name or f"AM_{branch}", branch, br.frm, br.to, kv_f, kv_t,
                       abs(i_f) * a_f, math.degrees(np.angle(i_f)), abs(i_t) * a_t, math.degrees(np.angle(i_t)),
                       float(s_in.real), float(s_in.imag), rating, loading, fault_a, fault, warn)
