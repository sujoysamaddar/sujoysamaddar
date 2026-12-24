"""Economic dispatch, radial reliability and cable checks."""
import math
from dataclasses import dataclass, field

from .system import PowerSystemError

# =============================================================================== economic dispatch
@dataclass
class CostCurve:
    """Quadratic generator cost  C(P) = a + b P + c P^2  ($/h, P in MW) within [pmin, pmax]."""
    name: str
    a: float
    b: float
    c: float
    pmin: float = 0.0
    pmax: float = 100.0

    def cost(self, p):
        return self.a + self.b * p + self.c * p * p

    def incremental(self, p):
        return self.b + 2.0 * self.c * p


@dataclass
class DispatchResult:
    demand: float
    lam: float                        # system incremental cost ($/MWh)
    dispatch: dict
    cost: float
    iterations: int
    at_limit: dict = field(default_factory=dict)

    def to_text(self):
        rows = [f"Economic dispatch: demand {self.demand:.2f} MW, lambda = {self.lam:.4f} $/MWh, cost = {self.cost:.2f} $/h"]
        for n, p in self.dispatch.items():
            rows.append(f"  {n:<10}{p:10.3f} MW   {self.at_limit.get(n, '')}")
        return "\n".join(rows)


def economic_dispatch(units, demand, loss_factors=None, tol=1e-9, max_iter=200):
    """Equal-incremental-cost dispatch (lambda iteration) honouring unit limits.  ``loss_factors`` are optional
    per-unit penalty factors {name: pf} (equal incremental cost *delivered*: pf * dC/dP = lambda)."""
    pf = loss_factors or {}
    if sum(u.pmax for u in units) < demand - 1e-9 or sum(u.pmin for u in units) > demand + 1e-9:
        raise PowerSystemError(f"demand {demand} MW is outside the capacity range "
                               f"[{sum(u.pmin for u in units)}, {sum(u.pmax for u in units)}] MW")

    def output(u, lam):
        f = pf.get(u.name, 1.0)
        if u.c <= 0:
            return u.pmax if f * u.b < lam else u.pmin
        p = (lam / f - u.b) / (2.0 * u.c)
        return min(u.pmax, max(u.pmin, p))

    lo = min(pf.get(u.name, 1.0) * u.incremental(u.pmin) for u in units) - 1.0
    hi = max(pf.get(u.name, 1.0) * u.incremental(u.pmax) for u in units) + 1.0
    lam = 0.5 * (lo + hi)
    it = 0
    for it in range(1, max_iter + 1):
        lam = 0.5 * (lo + hi)
        total = sum(output(u, lam) for u in units)
        if abs(total - demand) < tol:
            break
        if total < demand:
            lo = lam
        else:
            hi = lam
    disp = {u.name: output(u, lam) for u in units}
    limits = {u.name: ("at Pmax" if abs(disp[u.name] - u.pmax) < 1e-6 else "at Pmin" if abs(disp[u.name] - u.pmin) < 1e-6 else "")
              for u in units}
    return DispatchResult(demand, lam, disp, sum(u.cost(disp[u.name]) for u in units), it,
                          {k: v for k, v in limits.items() if v})


# =============================================================================== reliability
@dataclass
class Component:
    name: str
    failure_rate: float               # failures per year
    repair_hours: float               # mean time to repair (h)


@dataclass
class LoadPoint:
    name: str
    path: list                        # components in series between the source and the load point
    customers: int = 1
    load_kw: float = 0.0


@dataclass
class LoadPointIndices:
    name: str
    lam: float                        # interruptions / year
    unavailability: float             # hours / year
    avg_outage_h: float               # r = U / lambda
    customers: int
    load_kw: float


@dataclass
class ReliabilityResult:
    points: list
    saifi: float                      # interruptions per customer per year
    saidi: float                      # hours per customer per year
    caidi: float                      # hours per interruption
    asai: float                       # average service availability
    eens_kwh: float                   # expected energy not supplied (kWh / year)

    def to_text(self):
        rows = [f"{'load point':<12}{'lambda /yr':>11}{'U h/yr':>9}{'r h':>8}{'customers':>11}{'kW':>9}"]
        for p in self.points:
            rows.append(f"{p.name:<12}{p.lam:11.4f}{p.unavailability:9.3f}{p.avg_outage_h:8.2f}{p.customers:11d}{p.load_kw:9.1f}")
        rows.append(f"SAIFI {self.saifi:.4f} /yr   SAIDI {self.saidi:.3f} h/yr   CAIDI {self.caidi:.3f} h   "
                    f"ASAI {self.asai:.6f}   EENS {self.eens_kwh:.1f} kWh/yr")
        return "\n".join(rows)


def radial_reliability(load_points):
    """Reliability of a radial system: every component in a load point's series path interrupts it.
    lambda_s = sum(lambda_i), U_s = sum(lambda_i r_i), r_s = U_s / lambda_s; SAIFI, SAIDI, CAIDI, ASAI, EENS follow."""
    pts = []
    for lp in load_points:
        lam = sum(c.failure_rate for c in lp.path)
        u = sum(c.failure_rate * c.repair_hours for c in lp.path)
        pts.append(LoadPointIndices(lp.name, lam, u, u / lam if lam else 0.0, lp.customers, lp.load_kw))
    n = sum(p.customers for p in pts)
    if n == 0:
        raise PowerSystemError("no customers")
    saifi = sum(p.lam * p.customers for p in pts) / n
    saidi = sum(p.unavailability * p.customers for p in pts) / n
    return ReliabilityResult(pts, saifi, saidi, saidi / saifi if saifi else 0.0, 1.0 - saidi / 8760.0,
                             sum(p.load_kw * p.unavailability for p in pts))


def parallel_pair(a, b, repair_a=None):
    """Two redundant components, either one sufficient: failure rate
    lambda = lambda_a lambda_b (r_a + r_b) / 8760, repair time r = r_a r_b / (r_a + r_b) (hours, per year)."""
    lam = a.failure_rate * b.failure_rate * (a.repair_hours + b.repair_hours) / 8760.0
    r = a.repair_hours * b.repair_hours / (a.repair_hours + b.repair_hours)
    return Component(f"({a.name}||{b.name})", lam, r)


# =============================================================================== cables
K_FACTOR = {("Cu", "PVC"): 115.0, ("Cu", "XLPE"): 143.0, ("Al", "PVC"): 76.0, ("Al", "XLPE"): 94.0}   # IEC 60364-4-43 / 60949
RESISTIVITY_20C = {"Cu": 0.0172, "Al": 0.0282}                                                       # ohm mm^2 / m
TEMP_COEFF = {"Cu": 0.00393, "Al": 0.00403}


def conductor_resistance(area_mm2, material="Cu", temp_c=90.0):
    """DC resistance in ohm/km at ``temp_c``."""
    rho = RESISTIVITY_20C[material] * (1.0 + TEMP_COEFF[material] * (temp_c - 20.0))
    return rho * 1000.0 / area_mm2


def voltage_drop_percent(i_a, length_km, r_ohm_km, x_ohm_km, v_ll, pf=0.85, phases=3):
    """Voltage drop in % of the line voltage ``v_ll`` (V): 3-phase sqrt(3) I (R cos + X sin) L / V, single phase 2 I (...) L / V."""
    s = math.sqrt(1 - pf * pf)
    k = math.sqrt(3.0) if phases == 3 else 2.0
    return 100.0 * k * i_a * (r_ohm_km * pf + x_ohm_km * s) * length_km / v_ll


def min_area_for_fault(isc_ka, clearing_time_s, material="Cu", insulation="XLPE"):
    """Smallest conductor cross-section (mm^2) that withstands a short circuit adiabatically: S = I sqrt(t) / k."""
    try:
        k = K_FACTOR[(material, insulation)]
    except KeyError:
        raise PowerSystemError("material must be 'Cu'/'Al' and insulation 'PVC'/'XLPE'") from None
    return isc_ka * 1000.0 * math.sqrt(clearing_time_s) / k


@dataclass
class CableType:
    name: str
    area_mm2: float
    ampacity: float                   # A at the installation conditions (from the standard's table)
    r_ohm_km: float | None = None
    x_ohm_km: float = 0.08
    material: str = "Cu"
    insulation: str = "XLPE"


@dataclass
class CableCheck:
    cable: str
    ok: bool
    ampacity_ok: bool
    drop_pct: float
    drop_ok: bool
    area_min_mm2: float
    short_circuit_ok: bool
    derated_ampacity: float

    def __str__(self):
        return (f"{self.cable}: {'OK' if self.ok else 'FAIL'} (ampacity {self.derated_ampacity:.0f} A "
                f"{'ok' if self.ampacity_ok else 'LOW'}, drop {self.drop_pct:.2f} % {'ok' if self.drop_ok else 'HIGH'}, "
                f"short circuit needs {self.area_min_mm2:.1f} mm2 {'ok' if self.short_circuit_ok else 'TOO SMALL'})")


def check_cable(cable, i_load, length_km, v_ll, isc_ka, clearing_time, pf=0.85, max_drop_pct=3.0, derating=1.0, phases=3):
    """Check one cable: derated ampacity >= load, voltage drop <= limit, adiabatic short-circuit withstand."""
    r = cable.r_ohm_km if cable.r_ohm_km is not None else conductor_resistance(cable.area_mm2, cable.material)
    drop = voltage_drop_percent(i_load, length_km, r, cable.x_ohm_km, v_ll, pf, phases)
    amp = cable.ampacity * derating
    smin = min_area_for_fault(isc_ka, clearing_time, cable.material, cable.insulation)
    a_ok, d_ok, s_ok = amp >= i_load, drop <= max_drop_pct, cable.area_mm2 >= smin
    return CableCheck(cable.name, a_ok and d_ok and s_ok, a_ok, drop, d_ok, smin, s_ok, amp)


def select_cable(candidates, i_load, length_km, v_ll, isc_ka, clearing_time, **kw):
    """Smallest candidate (by area) that passes every check, or None; also returns all the checks."""
    checks = [(c, check_cable(c, i_load, length_km, v_ll, isc_ka, clearing_time, **kw))
              for c in sorted(candidates, key=lambda c: c.area_mm2)]
    for c, chk in checks:
        if chk.ok:
            return c, [k for _, k in checks]
    return None, [k for _, k in checks]
