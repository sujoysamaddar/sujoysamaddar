"""Cost model for charging-station design: capital cost of every component, running cost, and the economics.

    cm = CostModel()
    items = cm.capex_items(station)         # {"Transformer": 27000.0, "Chargers": ..., ...} in currency units
    cm.capex(station), cm.opex_year(station)
    npv(cashflows, 0.07), irr(cashflows), payback_years(cashflows)

The prices are *typical planning figures* (installed material, European market, order-of-magnitude): they make
alternatives comparable and show where the money goes, but a real project needs local quotations.  Every price is an
attribute of ``CostModel`` and can be replaced, or overridden in a ``.evs`` file with a ``costs`` line.
"""
import math
from dataclasses import dataclass, field

import numpy as np

SQRT3 = math.sqrt(3.0)


def _breaker_cost(table, i_a, isc_ka=20.0):
    """Cost of the breaker(s) carrying i_a: the smallest catalog frame, or parallel frames of the largest size."""
    from .components import BREAKERS, select_breaker
    if i_a > max(b.frame_a for b in BREAKERS):
        top = max(table)
        return math.ceil(i_a / top) * table[top]
    return _interp(table, select_breaker(i_a, isc_ka, margin=1.0).frame_a)


def _interp(table, x):
    """Piecewise-linear price at x from a {size: price} table (clamped at the ends)."""
    xs = sorted(table)
    return float(np.interp(x, xs, [table[k] for k in xs]))


@dataclass
class CostModel:
    currency: str = "EUR"
    transformer_eur: dict = field(default_factory=lambda: {
        100: 6500, 160: 8000, 250: 10500, 315: 12000, 400: 14000, 500: 16000, 630: 19000, 800: 23000, 1000: 27000,
        1250: 32000, 1600: 40000, 2000: 48000, 2500: 58000})
    mv_switchgear_eur: float = 25000.0
    lv_board_base_eur: float = 6000.0
    lv_board_eur_per_a: float = 10.0
    cable_eur_per_m: dict = field(default_factory=lambda: {
        16: 9, 25: 12, 35: 15, 50: 19, 70: 26, 95: 34, 120: 42, 150: 52, 185: 64, 240: 82, 300: 100})
    trench_eur_per_m: float = 60.0
    breaker_eur: dict = field(default_factory=lambda: {
        32: 120, 63: 150, 100: 350, 160: 500, 250: 800, 400: 1500, 630: 2500, 800: 3500, 1000: 4500, 1250: 6000,
        1600: 8500, 2000: 11000, 2500: 14000, 3200: 18000})
    ess_eur_per_kwh: float = 350.0
    ess_eur_per_kw: float = 120.0
    pv_eur_per_kwp: float = 800.0
    charger_install_factor: float = 0.25        # civil works, mounting and commissioning on top of the charger price
    grid_fee_eur_per_kva: float = 60.0          # connection charge
    site_fixed_eur: float = 15000.0             # design, permits, project management
    contingency: float = 0.10
    maintenance_pct: float = 0.03               # of the equipment capital cost, per year
    network_fee_dc_eur: float = 800.0           # per DC outlet per year (back office, payment, support)
    network_fee_ac_eur: float = 250.0
    discount_rate: float = 0.07
    days_per_year: float = 365.0

    # ------------------------------------------------------------------ capital cost
    def charger_eur(self, ctype):
        return ctype.cost_eur * (1.0 + self.charger_install_factor)

    def capex_items(self, st):
        """Capital cost by line item for a station (dict, in currency units)."""
        items = {}
        kva = st.transformer.kva
        items["Transformer"] = st.transformers * _interp(self.transformer_eur, kva)
        items["MV switchgear"] = self.mv_switchgear_eur
        items["Grid connection"] = st.transformer_kva() * self.grid_fee_eur_per_kva
        i_main = st.transformer_kva() * 1000.0 / (SQRT3 * st.grid.kv_lv * 1000.0)
        items["LV board and main breaker"] = (self.lv_board_base_eur + self.lv_board_eur_per_a * i_main +
                                              _breaker_cost(self.breaker_eur, i_main * 0.8))
        cable = brk = 0.0
        for cl in st.clusters:
            cable += cl.runs * cl.feeder_m * (_interp(self.cable_eur_per_m, cl.cable.area_mm2) + self.trench_eur_per_m / cl.runs)
            i_cl = cl.cable.ampacity * cl.runs * 0.9
            brk += _breaker_cost(self.breaker_eur, i_cl * 0.8)
        items["Feeder cables and trenching"] = cable
        items["Feeder breakers"] = brk
        items["Chargers (installed)"] = sum(self.charger_eur(ct) for _, ct in st.all_chargers())
        items["Stationary storage"] = sum(cl.ess.kwh * self.ess_eur_per_kwh + cl.ess.kw * self.ess_eur_per_kw for cl in st.clusters if cl.ess)
        items["Solar"] = sum(cl.pv.kwp * self.pv_eur_per_kwp for cl in st.clusters if cl.pv)
        items["Design, permits, project management"] = self.site_fixed_eur
        equipment = sum(items.values())
        items["Contingency"] = self.contingency * equipment
        return items

    def capex(self, st):
        return sum(self.capex_items(st).values())

    def equipment_capex(self, st):
        items = self.capex_items(st)
        return sum(v for k, v in items.items() if k not in ("Design, permits, project management", "Contingency"))

    # ------------------------------------------------------------------ running cost
    def opex_year(self, st):
        """Maintenance and network fees per year (the energy bill comes from the simulation)."""
        n_dc = sum(1 for _, ct in st.all_chargers() if ct.kind == "dc")
        n_ac = sum(1 for _, ct in st.all_chargers() if ct.kind == "ac")
        return self.maintenance_pct * self.equipment_capex(st) + n_dc * self.network_fee_dc_eur + n_ac * self.network_fee_ac_eur

    def annual_energy_cash(self, summary):
        """(revenue, energy cost, demand charge) per year from a simulated day's summary."""
        k = self.days_per_year
        return summary["revenue"] * k, summary["energy cost"] * k, summary["demand charge"] * k


# ------------------------------------------------------------------------------------ economics
def npv(cashflows, rate):
    """Net present value of yearly cash flows; index 0 is today (year 0)."""
    return float(sum(cf / (1.0 + rate) ** y for y, cf in enumerate(cashflows)))


def irr(cashflows, lo=-0.9, hi=5.0):
    """Internal rate of return by bisection; None when the cash flows never change sign."""
    f = lambda r: npv(cashflows, r)       # noqa: E731
    if f(lo) * f(hi) > 0:
        return None
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if f(lo) * f(mid) <= 0:
            hi = mid
        else:
            lo = mid
    return 0.5 * (lo + hi)


def payback_years(cashflows):
    """Years until the cumulative cash flow turns positive (interpolated), or None."""
    cum = 0.0
    for y, cf in enumerate(cashflows):
        prev = cum
        cum += cf
        if cum >= 0 and y > 0:
            return y - 1 + (-prev / cf if cf else 0.0)
    return None


def lcoc(costs, energies, rate):
    """Levelised cost of charging: discounted costs over discounted energy delivered (currency per kWh)."""
    den = sum(e / (1.0 + rate) ** y for y, e in enumerate(energies))
    return sum(c / (1.0 + rate) ** y for y, c in enumerate(costs)) / den if den > 0 else float("nan")
