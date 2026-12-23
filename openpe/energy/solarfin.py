"""Solar economics: self-consumption with optional battery, electricity bill with and without the plant, LCOE, NPV, IRR, payback.

    from openpe import solarfin as fin
    load = fin.load_profile("commercial", annual_kwh=250_000)
    r = fin.analyze(result.hourly["p_grid"], load,
                    capex=fin.Capex(per_kwp=850, kwp=result.plant.kwp, inverter_per_kw=60, ac_kw=100),
                    tariff=fin.Tariff(import_price=0.28, export_price=0.08, demand_per_kw_month=9.0),
                    battery=fin.BatterySpec(kwh=100, kw=50, cost_per_kwh=350),
                    degradation=0.0055, years=25, discount=0.06, price_escalation=0.025, inflation=0.02)
    print(r.to_text())

Every cash flow is in nominal money: prices escalate with ``price_escalation`` (electricity) and ``inflation`` (operating costs).  The discount rate is
nominal too.  Energy flows are hourly for each year of the project (production degrades, load can grow).  The battery is dispatched for
self-consumption (it charges from surplus PV and discharges to cover the load; it never charges from the grid) with a round-trip efficiency and
a state-of-charge window.  Not modelled: taxes and depreciation, financing (debt), capacity payments, time-of-use arbitrage.
"""
import math
from dataclasses import dataclass, field

import numpy as np

HOURS = 8760
MONTH_DAYS = (31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31)
_MONTH = np.concatenate([np.full(d * 24, m) for m, d in enumerate(MONTH_DAYS)])
_HOUR = np.tile(np.arange(24), 365)
_WEEKDAY = np.repeat(np.arange(365) % 7, 24)                      # 0 = the first day of the year

_SHAPES = {                                                       # hourly weights over a day (relative)
    "residential": [0.55, 0.5, 0.48, 0.47, 0.5, 0.65, 0.95, 1.1, 0.9, 0.75, 0.7, 0.72, 0.8, 0.75, 0.72, 0.8, 1.0, 1.4, 1.65, 1.6, 1.4, 1.1, 0.8, 0.62],
    "commercial": [0.35, 0.33, 0.33, 0.33, 0.35, 0.45, 0.7, 1.0, 1.3, 1.45, 1.5, 1.5, 1.45, 1.5, 1.5, 1.45, 1.3, 1.0, 0.7, 0.55, 0.45, 0.4, 0.37, 0.35],
    "industrial": [0.8, 0.8, 0.8, 0.8, 0.85, 0.95, 1.1, 1.2, 1.2, 1.2, 1.2, 1.2, 1.15, 1.2, 1.2, 1.2, 1.15, 1.1, 1.0, 0.95, 0.9, 0.85, 0.8, 0.8],
    "flat": [1.0] * 24,
}
_WEEKEND = {"residential": 1.1, "commercial": 0.55, "industrial": 0.8, "flat": 1.0}
_SEASON = {"residential": 0.15, "commercial": 0.08, "industrial": 0.03, "flat": 0.0}      # winter peak (+/- fraction)


def load_profile(kind="commercial", annual_kwh=100_000.0, noise=0.05, seed=1):
    """Hourly load (kWh per hour) for a year: a daily shape (``residential``, ``commercial``, ``industrial``, ``flat``), weekends, a winter/summer
    swing and some noise, scaled to ``annual_kwh``."""
    if kind not in _SHAPES:
        raise ValueError(f"unknown load kind {kind!r}; choose from {', '.join(_SHAPES)}")
    shape = np.array(_SHAPES[kind])[_HOUR]
    weekend = (_WEEKDAY % 7) >= 5
    shape = shape * np.where(weekend, _WEEKEND[kind], 1.0)
    shape = shape * (1.0 + _SEASON[kind] * np.cos(2 * np.pi * (_MONTH + 0.5 - 0.5) / 12.0))
    rng = np.random.default_rng(seed)
    shape = shape * (1.0 + noise * rng.standard_normal(HOURS))
    shape = np.clip(shape, 0.01, None)
    return shape * annual_kwh / shape.sum()


@dataclass
class Capex:
    per_kwp: float = 900.0               # modules, structure, installation and the rest of the plant except the inverter, per kWp DC
    kwp: float = 100.0
    inverter_per_kw: float = 70.0
    ac_kw: float = 100.0
    fixed: float = 0.0                   # grid connection, permits, design ...
    subsidy: float = 0.0                 # up-front grant, money
    itc: float = 0.0                     # tax credit as a fraction of the plant cost, received in year 1

    @property
    def total(self):
        return self.per_kwp * self.kwp + self.inverter_per_kw * self.ac_kw + self.fixed


@dataclass
class Tariff:
    import_price: object = 0.25          # per kWh: a number, 24 hourly values, or 8760 values
    export_price: object = 0.07          # per kWh (number, 24 or 8760 values); None = net metering at the retail price of the hour
    fixed_per_year: float = 0.0
    demand_per_kw_month: float = 0.0     # on the highest hourly import of each month
    feed_in_premium: float = 0.0         # extra per kWh produced, for ``premium_years``
    premium_years: int = 0

    @staticmethod
    def _series(v):
        if v is None:
            return None
        a = np.asarray(v, float)
        if a.ndim == 0:
            return np.full(HOURS, float(a))
        if a.shape == (24,):
            return a[_HOUR]
        if a.shape == (HOURS,):
            return a
        raise ValueError("a price is a number, 24 hourly values or 8760 values")

    def import_series(self):
        return self._series(self.import_price)

    def export_series(self):
        s = self._series(self.export_price)
        return self.import_series() if s is None else s


@dataclass
class BatterySpec:
    kwh: float = 0.0
    kw: float = 0.0                      # charge and discharge power limit
    efficiency: float = 0.92             # round trip
    soc_min: float = 0.10
    soc_max: float = 1.0
    cost_per_kwh: float = 350.0
    life_years: int = 12                 # replaced after this many years
    degradation: float = 0.02            # capacity loss per year

    def __post_init__(self):
        if self.kwh > 0 and self.kw <= 0:
            self.kw = self.kwh / 2.0


def dispatch(pv, load, battery=None, cap_scale=1.0):
    """Hourly energy flows.  Returns a dict of arrays: import, export, direct (PV used on site), charge, discharge, soc."""
    pv, load = np.asarray(pv, float), np.asarray(load, float)
    direct = np.minimum(pv, load)
    surplus = pv - direct
    deficit = load - direct
    imp, exp = deficit.copy(), surplus.copy()
    charge, discharge, soc = np.zeros(HOURS), np.zeros(HOURS), np.zeros(HOURS)
    if battery is not None and battery.kwh > 0:
        cap = battery.kwh * cap_scale
        eta = math.sqrt(battery.efficiency)
        lo, hi = battery.soc_min * cap, battery.soc_max * cap
        e = lo
        pmax = battery.kw
        for k in range(HOURS):
            s, d = surplus[k], deficit[k]
            if s > 0 and e < hi:
                c = min(s, pmax, (hi - e) / eta)
                e += c * eta
                charge[k] = c
                exp[k] = s - c
            elif d > 0 and e > lo:
                out = min(d, pmax, (e - lo) * eta)
                e -= out / eta
                discharge[k] = out
                imp[k] = d - out
            soc[k] = e
    return {"import": imp, "export": exp, "direct": direct, "charge": charge, "discharge": discharge, "soc": soc}


def bill(flows, tariff, year_factor=1.0):
    """Cost of the electricity bought minus the credit for exports in one year (money), at the year's price level ``year_factor``."""
    imp, exp = flows["import"], flows["export"]
    ip, ep = tariff.import_series(), tariff.export_series()
    energy = float(np.sum(imp * ip)) - float(np.sum(exp * ep))
    demand = 0.0
    if tariff.demand_per_kw_month:
        demand = float(sum(imp[_MONTH == m].max() for m in range(12)) * tariff.demand_per_kw_month)
    return (energy + demand) * year_factor + tariff.fixed_per_year * year_factor


@dataclass
class FinanceResult:
    capex: float
    cashflow: np.ndarray                 # years 0 ... N, nominal money
    npv: float
    irr: float
    payback: float                       # simple, years (None when not reached)
    discounted_payback: float
    lcoe: float                          # money per kWh produced
    year1: dict
    self_consumption: float              # share of the production used on site (directly or through the battery)
    self_sufficiency: float              # share of the load covered by the plant
    co2_avoided_t: float
    discount: float
    years: int
    bill_without: float
    bill_with: float
    breakdown: dict = field(default_factory=dict)

    def to_text(self):
        y = self.year1
        f = lambda x: "n/a" if x is None else f"{x:.1f} years"                                  # noqa: E731
        out = [f"investment {self.capex:,.0f}; {self.years}-year project at a {100 * self.discount:.1f} % discount rate",
               f"year 1: production {y['production']:,.0f} kWh, used on site {y['direct'] + y['battery']:,.0f} kWh "
               f"(direct {y['direct']:,.0f}, through the battery {y['battery']:,.0f}), exported {y['export']:,.0f} kWh, bought {y['import']:,.0f} kWh",
               f"self-consumption {100 * self.self_consumption:.1f} %, self-sufficiency {100 * self.self_sufficiency:.1f} %",
               f"electricity bill {self.bill_without:,.0f} without the plant, {self.bill_with:,.0f} with it: saving {self.bill_without - self.bill_with:,.0f} in year 1",
               f"LCOE {self.lcoe:.4f} per kWh; NPV {self.npv:,.0f}; IRR " + ("n/a" if self.irr is None else f"{100 * self.irr:.1f} %") +
               f"; payback {f(self.payback)}, discounted {f(self.discounted_payback)}",
               f"CO2 avoided over the project {self.co2_avoided_t:,.0f} t"]
        return "\n".join(out)


def _irr(cf):
    if not (cf.min() < 0 < cf.max()):
        return None
    lo, hi = -0.99, 10.0
    npv = lambda r: float(np.sum(cf / (1.0 + r) ** np.arange(len(cf))))                          # noqa: E731
    if npv(lo) * npv(hi) > 0:
        return None
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if npv(lo) * npv(mid) <= 0:
            hi = mid
        else:
            lo = mid
    return 0.5 * (lo + hi)


def _payback(cum):
    for k in range(1, len(cum)):
        if cum[k] >= 0 > cum[k - 1]:
            return float(k - 1 + (-cum[k - 1]) / (cum[k] - cum[k - 1]))
    return None


def analyze(pv_kwh, load_kwh, capex=None, tariff=None, battery=None, years=25, degradation=0.0055, discount=0.06, price_escalation=0.02,
            inflation=0.02, opex_per_kwp=12.0, load_growth=0.0, inverter_replacement=(12, 0.6), co2_kg_per_kwh=0.4,
            kwp=None, battery_in_capex=True):
    """Project economics.  ``pv_kwh`` is the first-year hourly energy to the grid (8760 values, kWh per hour), ``load_kwh`` the hourly consumption.
    ``inverter_replacement`` = (year, fraction of the original inverter cost); None for no replacement."""
    capex = capex or Capex()
    tariff = tariff or Tariff()
    if kwp is not None:
        capex.kwp = kwp
    pv1 = np.asarray(pv_kwh, float)
    load1 = np.asarray(load_kwh, float)
    if pv1.shape != (HOURS,) or load1.shape != (HOURS,):
        raise ValueError("pv and load need 8760 hourly values")
    bat_cost = (battery.kwh * battery.cost_per_kwh) if battery and battery_in_capex else 0.0
    invest = capex.total + bat_cost
    net_invest = invest - capex.subsidy
    cf = np.zeros(years + 1)
    cf[0] = -net_invest
    disc_e = 0.0
    disc_cost = net_invest
    prod_tot = 0.0
    year1 = None
    for y in range(1, years + 1):
        deg = (1.0 - degradation) ** (y - 1)
        pv = pv1 * deg
        load = load1 * (1.0 + load_growth) ** (y - 1)
        cap_scale = (1.0 - battery.degradation) ** ((y - 1) % battery.life_years) if battery else 1.0
        flows = dispatch(pv, load, battery, cap_scale)
        price = (1.0 + price_escalation) ** y
        base = dispatch(np.zeros(HOURS), load)
        b_without, b_with = bill(base, tariff, price), bill(flows, tariff, price)
        saving = b_without - b_with
        prem = tariff.feed_in_premium * float(pv.sum()) * (1.0 + inflation) ** y if y <= tariff.premium_years else 0.0
        opex = opex_per_kwp * capex.kwp * (1.0 + inflation) ** y
        repl = 0.0
        if inverter_replacement and y == inverter_replacement[0]:
            repl += capex.inverter_per_kw * capex.ac_kw * inverter_replacement[1] * (1.0 + inflation) ** y
        if battery and battery.kwh > 0 and y % battery.life_years == 0 and y < years:
            repl += battery.kwh * battery.cost_per_kwh * 0.7 * (1.0 + inflation) ** y                 # replacement cheaper than new
        credit = capex.itc * capex.total if y == 1 else 0.0
        cf[y] = saving + prem - opex - repl + credit
        d = (1.0 + discount) ** y
        disc_e += float(pv.sum()) / d
        disc_cost += (opex + repl) / d
        prod_tot += float(pv.sum())
        if y == 1:
            year1 = {"production": float(pv.sum()), "direct": float(flows["direct"].sum()), "battery": float(flows["discharge"].sum()),
                     "export": float(flows["export"].sum()), "import": float(flows["import"].sum()), "load": float(load.sum()),
                     "bill_without": b_without, "bill_with": b_with}
    disc = np.array([(1.0 + discount) ** k for k in range(years + 1)])
    npv = float(np.sum(cf / disc))
    cum = np.cumsum(cf)
    dcum = np.cumsum(cf / disc)
    on_site = year1["direct"] + year1["battery"]
    return FinanceResult(
        invest, cf, npv, _irr(cf), _payback(cum), _payback(dcum), disc_cost / disc_e if disc_e > 0 else float("nan"), year1,
        on_site / year1["production"] if year1["production"] else 0.0, on_site / year1["load"] if year1["load"] else 0.0,
        prod_tot * co2_kg_per_kwh / 1000.0, discount, years, year1["bill_without"], year1["bill_with"],
        {"plant": capex.total, "battery": bat_cost, "subsidy": capex.subsidy})


def plot_cashflow(result, save=None):
    from ..core.plotstyle import CURVES, style
    import matplotlib
    matplotlib.use("Agg", force=False)
    import matplotlib.pyplot as plt
    with style():
        fig, ax = plt.subplots(figsize=(8.5, 4))
        yrs = np.arange(len(result.cashflow))
        ax.bar(yrs, result.cashflow, color=[CURVES[1] if v < 0 else CURVES[2] for v in result.cashflow], alpha=0.8)
        ax2 = ax.twinx()
        ax2.plot(yrs, np.cumsum(result.cashflow), color=CURVES[0])
        ax2.axhline(0, color="#6b7280", lw=0.8)
        ax2.spines["right"].set_visible(True)
        ax.set_xlabel("year")
        ax.set_ylabel("cash flow")
        ax2.set_ylabel("cumulative", color=CURVES[0])
        ax.set_title(f"NPV {result.npv:,.0f}, payback " + ("n/a" if result.payback is None else f"{result.payback:.1f} years"))
        ax.grid(axis="x", visible=False)
        fig.tight_layout()
        if save:
            fig.savefig(save, dpi=140)
    return fig
