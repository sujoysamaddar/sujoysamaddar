"""Charging-station design and planning.

    brief  = Brief(vehicles_per_day=220, dc_share=0.45, targets=Targets(max_lost_pct=3), site=Site(import_limit_kw=500))
    design = design_station(brief)             # sizes outlets, chargers, transformer, feeders and storage
    plan   = plan_expansion(brief, design)     # years of demand growth: staged build-out against building big at once
    rows   = sweep(brief, design.spec, "n_dc", [2, 3, 4, 5, 6])

How the design is found
  1. *Queueing*: the busiest hour's arrival rate times the time a vehicle occupies an outlet is the offered load in
     erlangs; the Erlang-B formula gives the number of outlets for a target blocking probability.  The time on a DC
     charger comes from the battery model (constant-current / constant-voltage with the taper above 80 %), so a faster
     charger really does shorten it.
  2. *Simulation*: the station built from that starting point is simulated for a day with several random vehicle
     sequences.  The service targets (vehicles lost in the queue, sessions reaching their target charge, waiting time)
     are checked, and the design is improved one step at a time: another outlet of the kind that is short, a more
     powerful charger, a larger transformer, or stationary storage when a grid limit binds.
  3. *Cost*: the capital cost of every component, the running costs and the day's energy economics give the annual cash
     flow; ``plan_expansion`` turns it into a roadmap with net present value, internal rate of return and payback.

The result is a design to test and refine, not a final engineering design: demand is a statistical day, prices are
planning figures (see ``costs.py``) and the simulation is the one in ``station.py``.
"""
import math
from dataclasses import dataclass, field, replace

import numpy as np

from .battery import BatteryPack
from .components import CABLES, CHARGERS, select_feeder, select_transformer
from .costs import CostModel, irr, lcoc, npv, payback_years
from .station import Cluster, EssSpec, GridSpec, PvSpec, Station, Tariff, simulate
from .vehicles import CATALOG, DEFAULT_MIX, HOURLY_SHAPE, SHAPES

SQRT3 = math.sqrt(3.0)
DC_LADDER = ("DC50", "DC150", "DC350")
AC_LADDER = ("AC7", "AC11", "AC22")


# ------------------------------------------------------------------------------------ the brief
@dataclass
class Targets:
    max_lost_pct: float = 3.0           # vehicles that give up in the queue
    min_met_pct: float = 85.0           # sessions that reach their target charge before the vehicle leaves
    max_wait_min: float = 8.0           # mean wait for an outlet
    max_tx_loading: float = 1.0         # transformer loading at the peak (per unit)


@dataclass
class Site:
    import_limit_kw: float | None = None       # contracted / available grid import (None: sized freely)
    max_outlets: int = 40
    max_clusters: int = 4
    budget: float | None = None                # capital budget (currency units)
    pv_kwp: float = 0.0
    allow_storage: bool = True
    max_ess_kwh: float = 2000.0


@dataclass
class Brief:
    name: str = "EV charging station"
    vehicles_per_day: float = 150.0
    dc_share: float = 0.5               # share of vehicles that want a fast charger
    mix: dict | None = None
    shape: str = "commuter"
    park_hours: float = 4.0
    targets: Targets = field(default_factory=Targets)
    site: Site = field(default_factory=Site)
    grid: GridSpec = field(default_factory=GridSpec)
    tariff: Tariff = field(default_factory=Tariff)
    policy: str = "urgency"
    ess_mode: str = "peak_shave"
    dc_type: str | None = None                 # None: chosen from the vehicles and the dwell
    ac_type: str | None = None
    clusters: int | None = None
    fast_target: float = 0.80           # state of charge wanted when leaving
    park_target: float = 0.95
    seeds: tuple = (1, 2, 3)
    dt_min: float = 2.0                 # simulation step used while designing


@dataclass
class Spec:
    """Everything the design search changes."""
    n_dc: int
    n_ac: int
    dc_type: str
    ac_type: str
    clusters: int = 0                   # 0: one cluster per eight outlets, up to the site limit
    ess_kwh: float = 0.0
    ess_kw: float = 0.0
    pv_kwp: float = 0.0
    tx_diversity: float = 0.65          # transformer sized for this fraction of the installed charger power
    vehicles_per_day: float | None = None


# ------------------------------------------------------------------------------------ queueing
def erlang_b(offered, n):
    """Blocking probability of n outlets for an offered load in erlangs (recursive form, numerically stable)."""
    b = 1.0
    for k in range(1, int(n) + 1):
        b = offered * b / (k + offered * b)
    return b


def outlets_for(offered, blocking=0.02, n_max=500):
    """Smallest number of outlets whose Erlang-B blocking is at most ``blocking``."""
    if offered <= 0:
        return 0
    for n in range(1, n_max + 1):
        if erlang_b(offered, n) <= blocking:
            return n
    return n_max


def charge_hours(vtype, soc0, soc1, p_cap_kw, dt_min=0.5):
    """Hours a vehicle takes from soc0 to soc1 on a DC charger limited to p_cap_kw (battery model, taper included)."""
    pack = BatteryPack(vtype.capacity_kwh, vtype.cells, soc0, vtype.c_rate)
    t = 0.0
    while pack.soc < soc1 - 1e-9 and t < 600.0:
        p = min(p_cap_kw, vtype.max_dc_kw, pack.max_charge_power())
        if pack.charge(p, dt_min / 60.0) <= 1e-6:
            break
        t += dt_min
    return t / 60.0


def fast_session_hours(brief, dc_type, overhead_min=3.0):
    """Mean time a fast-charging vehicle occupies a DC outlet of type ``dc_type`` (to 80 %), weighted by the vehicle mix."""
    mix = brief.mix or DEFAULT_MIX
    tot = sum(mix.values())
    rated = CHARGERS[dc_type].rated_kw
    hours = 0.0
    for name, w in mix.items():
        hours += w / tot * np.mean([charge_hours(CATALOG[name], s0, 0.8, rated) for s0 in (0.10, 0.25, 0.40, 0.55)])
    return hours + overhead_min / 60.0


def peak_hour_fraction(shape):
    s = np.asarray(SHAPES[shape] if isinstance(shape, str) else (shape or HOURLY_SHAPE), float)
    return float(s.max() / s.sum())


def analytic_start(brief, blocking=0.02):
    """First sizing from queueing theory: outlets for the busiest hour at a target blocking probability."""
    lam = brief.vehicles_per_day * peak_hour_fraction(brief.shape)            # vehicles per hour at the peak
    dc_type = brief.dc_type
    if dc_type is None:
        dc_type = DC_LADDER[-1]
        for t in DC_LADDER:
            if fast_session_hours(brief, t) <= 0.6:                           # a fast stop of at most about 35 minutes
                dc_type = t
                break
    t_dc = fast_session_hours(brief, dc_type)
    n_dc = outlets_for(lam * brief.dc_share * t_dc, blocking) if brief.dc_share > 0 else 0
    mix = brief.mix or DEFAULT_MIX
    truck_share = mix.get("truck", 0.0) / sum(mix.values())
    ac_type = brief.ac_type or ("AC22" if truck_share >= 0.15 else "AC11")        # cars accept at most 11 kW AC; only trucks use 22
    n_ac = outlets_for(lam * (1 - brief.dc_share) * brief.park_hours, blocking) if brief.dc_share < 1 else 0
    return Spec(n_dc, n_ac, dc_type, ac_type, pv_kwp=brief.site.pv_kwp, vehicles_per_day=brief.vehicles_per_day)


# ------------------------------------------------------------------------------------ build and evaluate
def _group_power(types):
    return sum(CHARGERS[t].rated_kw / CHARGERS[t].efficiency(CHARGERS[t].rated_kw) for t in types)


def _feeder_for(i_a, length_m):
    """Smallest catalog cable (up to four runs); beyond that, as many parallel 300 mm2 runs as the current needs."""
    try:
        return select_feeder(max(i_a, 20.0), length_m / 1000.0, 400.0, isc_ka=12.0)
    except ValueError:
        c300 = CABLES[-1]
        return c300, math.ceil(i_a / (c300.ampacity * 0.85))


def build_station(brief, spec):
    """The station described by a spec: outlets spread over clusters, feeders and transformer sized for the duty."""
    site = brief.site
    total = spec.n_dc + spec.n_ac
    k = spec.clusters or max(1, min(site.max_clusters, math.ceil(total / 8)))
    k = max(1, min(k, max(total, 1)))
    cl_types = [[] for _ in range(k)]
    for i in range(spec.n_dc):
        cl_types[i % k].append(spec.dc_type)
    for i in range(spec.n_ac):
        cl_types[(i + spec.n_dc) % k].append(spec.ac_type)
    clusters = []
    for ci, types in enumerate(cl_types):
        p_peak = _group_power(types) * 0.8
        length = 60.0 + 40.0 * ci
        cable, runs = _feeder_for(p_peak * 1000.0 / (SQRT3 * 400.0 * 0.97) if types else 20.0, length)
        ess = None
        if spec.ess_kwh > 0:
            ess = EssSpec(spec.ess_kwh / k, spec.ess_kw / k, 0.5)
        pv = PvSpec(spec.pv_kwp, 0.8, 0.1) if (spec.pv_kwp > 0 and ci == 0) else None
        clusters.append(Cluster(chr(ord("A") + ci), [CHARGERS[t] for t in types], length, cable, runs, ess, pv))
    kva = _group_power([t for ts in cl_types for t in ts]) * spec.tx_diversity / 0.97
    if site.import_limit_kw:                                    # storage sits on the LV side: the transformer carries the net import only
        kva = min(kva, site.import_limit_kw / 0.97 * 1.1)
    count = 1
    if kva > 2500:
        count = math.ceil(kva / 2500)
        kva /= count
    tx = select_transformer(max(kva, 100.0))
    grid = replace(brief.grid, limit_kw=site.import_limit_kw if site.import_limit_kw else brief.grid.limit_kw)
    return Station(brief.name, grid, tx, count, clusters, brief.tariff, brief.policy, brief.ess_mode, 1.0,
                   int(round(spec.vehicles_per_day or brief.vehicles_per_day)), brief.dc_share, brief.mix, None,
                   brief.shape, brief.park_hours, brief.fast_target, brief.park_target, brief.seeds[0])


@dataclass
class Evaluation:
    lost_pct: float
    met_pct: float
    mean_wait_min: float
    peak_import_kw: float
    tx_loading: float
    limit_binding: float                # fraction of the busy time spent at the import limit
    lost_fast: int
    lost_parked: int
    energy_kwh: float
    revenue: float                      # per day
    energy_cost: float
    demand_charge: float
    unmet_kwh: float
    met_fast: float
    met_parked: float
    seeds: int
    result: object = field(default=None, repr=False)


def evaluate(station, brief, seeds=None, dt_min=None):
    """Simulate a day for each seed and average the figures the targets are about."""
    seeds = seeds or brief.seeds
    dt = dt_min or brief.dt_min
    rows = []
    last = None
    for sd in seeds:
        res = simulate(station, None, 24.0, dt, None, sd)
        s = res.summary()
        served, lost = s["vehicles served"], s["vehicles lost (queue timeout)"]
        busy = res.p_out > 0.03 * max(res.p_out.max(), 1e-9)
        bind = float(np.mean(res.p_import[busy] >= 0.97 * res.limit_kw)) if busy.any() else 0.0
        def reachable(x):
            """Could the vehicle itself have taken the energy it needed within its stay?  (Its own inlet limit, not the charger's.)"""
            vt = CATALOG[x.vtype]
            cap = vt.capacity_kwh
            need = max(0.0, x.soc_target - x.soc_in) * cap
            rate = vt.max_dc_kw * 0.6 if "DC" in x.charger else vt.max_ac_kw * vt.obc_eff
            return x.satisfied or rate * (x.end_min - x.arrive_min) / 60.0 >= 1.1 * need

        def met(kind):
            ss = [x for x in res.sessions if (x.fast == kind) and reachable(x)]
            return 100.0 * sum(x.satisfied for x in ss) / len(ss) if ss else 100.0
        ss_all = [x for x in res.sessions if reachable(x)]
        met_all = 100.0 * sum(x.satisfied for x in ss_all) / len(ss_all) if ss_all else 100.0
        rows.append((100.0 * lost / max(served + lost, 1), met_all, s["average wait (min)"], s["peak import (kW)"],
                     float(res.tx_loading.max()), bind, sum(1 for v in res.balked if v.fast), sum(1 for v in res.balked if not v.fast),
                     s["energy delivered to batteries (kWh)"], s["revenue"], s["energy cost"], s["demand charge"],
                     s["unmet energy at departure (kWh)"], met(True), met(False)))
        last = res
    m = np.mean(rows, axis=0)
    return Evaluation(float(m[0]), float(m[1]), float(m[2]), float(m[3]), float(m[4]), float(m[5]), int(round(m[6])), int(round(m[7])),
                      float(m[8]), float(m[9]), float(m[10]), float(m[11]), float(m[12]), float(m[13]), float(m[14]), len(seeds), last)


def check_targets(ev, brief, margin=0.0):
    """List of (name, value, limit, ok, '<=' or '>=') for the service targets.  A ``margin`` (e.g. 0.1) demands that
    much headroom: used when trimming a design so that it does not sit exactly on a limit."""
    t = brief.targets
    lost, wait = t.max_lost_pct * (1 - margin), t.max_wait_min * (1 - margin)
    met = t.min_met_pct + margin * (100.0 - t.min_met_pct)
    return [("vehicles lost in the queue (%)", ev.lost_pct, lost, ev.lost_pct <= lost, "<="),
            ("reachable sessions reaching the target charge (%)", ev.met_pct, met, ev.met_pct >= met, ">="),
            ("mean wait for an outlet (min)", ev.mean_wait_min, wait, ev.mean_wait_min <= wait, "<="),
            ("transformer loading at the peak", ev.tx_loading, t.max_tx_loading, ev.tx_loading <= t.max_tx_loading + 1e-9, "<=")]


# ------------------------------------------------------------------------------------ the search
@dataclass
class Design:
    brief: Brief
    spec: Spec
    station: Station
    evaluation: Evaluation
    checks: list
    capex_items: dict
    capex: float
    opex_year: float
    feasible: bool
    history: list = field(default_factory=list)
    notes: list = field(default_factory=list)
    cost: CostModel = field(default_factory=CostModel)

    def annual(self):
        """Annual revenue, energy cost, demand charge and operating margin from the simulated day."""
        k = self.cost.days_per_year
        e = self.evaluation
        return {"revenue": e.revenue * k, "energy cost": e.energy_cost * k, "demand charge": e.demand_charge * k,
                "running cost": self.opex_year, "operating margin": (e.revenue - e.energy_cost - e.demand_charge) * k - self.opex_year}

    def to_text(self):
        b, sp, e, st = self.brief, self.spec, self.evaluation, self.station
        cur = self.cost.currency
        rows = [f"Design for '{b.name}': {b.vehicles_per_day:g} vehicles/day, {100 * b.dc_share:.0f} % fast charging, "
                f"{'feasible' if self.feasible else 'NOT FEASIBLE within the limits'}",
                f"  outlets          {sp.n_dc} x {sp.dc_type} (DC)  +  {sp.n_ac} x {sp.ac_type} (AC)  in {len(st.clusters)} cluster(s)",
                f"  transformer      {st.transformers} x {st.transformer.kva:g} kVA  (sized for {100 * sp.tx_diversity:.0f} % of the installed charger power)",
                "  feeders          " + ", ".join(f"{c.name}: {c.runs} x {c.cable.area_mm2:g} mm2, {c.feeder_m:g} m" for c in st.clusters),
                "  storage          " + (f"{sp.ess_kwh:g} kWh / {sp.ess_kw:g} kW" if sp.ess_kwh else "none") +
                (f";  solar {sp.pv_kwp:g} kWp" if sp.pv_kwp else ""),
                f"  grid import      {st.import_limit_kw():.0f} kW available", "",
                f"  Service targets (average of {e.seeds} simulated days)"]
        for name, val, lim, ok, op in self.checks:
            rows.append(f"    {'OK ' if ok else 'FAIL'} {name:<42}{val:8.2f}  (limit {op} {lim:g})")
        rows += ["", f"  Capital cost ({cur})"]
        rows += [f"    {k:<40}{v:12,.0f}" for k, v in self.capex_items.items()]
        a = self.annual()
        rows += [f"    {'TOTAL':<40}{self.capex:12,.0f}", "", f"  Operation per year ({cur})",
                 f"    revenue {a['revenue']:12,.0f}   energy {a['energy cost']:10,.0f}   demand charge {a['demand charge']:9,.0f}   "
                 f"maintenance and fees {a['running cost']:9,.0f}",
                 f"    operating margin {a['operating margin']:12,.0f}" +
                 (f"   simple payback {self.capex / a['operating margin']:.1f} years" if a["operating margin"] > 0 else "   (no payback at these prices)")]
        if self.notes:
            rows += ["", "  Notes"] + [f"    - {n}" for n in self.notes]
        if self.history:
            rows += ["", "  Search steps (each re-simulated)"] + [f"    - {a}" for a in _group_actions(self.history).split("; ")]
        return "\n".join(rows)

    def to_evs(self):
        return station_to_evs(self.station, self.brief)


def _limits_ok(spec, brief):
    return spec.n_dc + spec.n_ac <= brief.site.max_outlets


def _improve(spec, ev, brief, cost):
    """Return (new spec, action text) that addresses the biggest shortfall, or (None, reason)."""
    t, site = brief.targets, brief.site
    sp = replace(spec)
    short_q = ev.lost_pct > t.max_lost_pct or ev.mean_wait_min > t.max_wait_min
    if short_q:
        fast_short = ev.lost_fast >= ev.lost_parked if (ev.lost_fast + ev.lost_parked) else brief.dc_share >= 0.5
        if fast_short and brief.dc_share > 0:
            sp.n_dc += 1
            act = f"add a {sp.dc_type} fast outlet (vehicles are queueing for DC chargers: {ev.lost_pct:.1f} % lost, wait {ev.mean_wait_min:.1f} min)"
        elif brief.dc_share < 1:
            sp.n_ac += 1
            act = f"add a {sp.ac_type} parking post (parked vehicles are giving up: {ev.lost_pct:.1f} % lost)"
        else:
            return None, "no outlet type to add"
        if not _limits_ok(sp, brief):
            return None, f"the site allows only {site.max_outlets} outlets"
        return sp, act
    if ev.met_pct < t.min_met_pct:
        if ev.limit_binding > 0.05 or ev.tx_loading > 0.97:
            if site.import_limit_kw is None and sp.tx_diversity < 1.0 - 1e-9:
                sp.tx_diversity = min(1.0, sp.tx_diversity + 0.15)
                return sp, f"raise the transformer to {100 * sp.tx_diversity:.0f} % of the charger power (the import limit binds {100 * ev.limit_binding:.0f} % of the busy time)"
            if site.allow_storage and sp.ess_kwh + 100 <= site.max_ess_kwh:
                sp.ess_kwh += 100.0
                sp.ess_kw += 50.0
                return sp, f"add 100 kWh / 50 kW of stationary storage (the grid limit binds {100 * ev.limit_binding:.0f} % of the busy time)"
            if ev.limit_binding > 0.05:
                return None, (f"the grid limit still binds {100 * ev.limit_binding:.0f} % of the busy time and "
                              f"{'storage is not allowed' if not site.allow_storage else f'storage is at its maximum ({site.max_ess_kwh:g} kWh)'}: "
                              f"raise the import limit or the storage limit, or accept a lower service level")
        fast_worse = ev.met_fast < ev.met_parked
        if fast_worse and sp.dc_type != DC_LADDER[-1] and brief.dc_share > 0 and brief.dc_type is None:
            sp.dc_type = DC_LADDER[DC_LADDER.index(sp.dc_type) + 1]
            return sp, f"upgrade the fast chargers to {sp.dc_type} (only {ev.met_fast:.0f} % of fast sessions reach {100 * brief.fast_target:.0f} %)"
        trucks = (brief.mix or DEFAULT_MIX).get("truck", 0.0) > 0
        if not fast_worse and sp.ac_type == "AC11" and trucks and brief.ac_type is None and brief.dc_share < 1:
            sp.ac_type = "AC22"
            return sp, f"upgrade the parking posts to {sp.ac_type} (only {ev.met_parked:.0f} % of parked sessions reach {100 * brief.park_target:.0f} %)"
        kind = "fast" if fast_worse else "parked"
        return None, (f"{kind} sessions still end short of their target charge ({ev.met_fast if fast_worse else ev.met_parked:.0f} % reach it): "
                      f"the stay is shorter than the chargers (or the vehicles' own limits) need; lower the target charge or lengthen the stay")
    if ev.tx_loading > t.max_tx_loading:
        return None, "transformer loading exceeds its limit (reduce the charger power or add storage)"
    return None, "nothing to improve"


def _trim(spec, brief, margin=0.1, max_steps=40):
    """Remove outlets while the targets still hold with headroom: the Erlang-B start assumes vehicles leave at once when
    every outlet is busy, but they wait up to 15-30 minutes, so fewer outlets usually serve the same demand."""
    sp, removed = replace(spec), 0
    for _ in range(max_steps):
        for kind in ("n_ac", "n_dc"):
            if getattr(sp, kind) <= (1 if (kind == "n_dc" and brief.dc_share > 0) or (kind == "n_ac" and brief.dc_share < 1) else 0):
                continue
            trial = replace(sp)
            setattr(trial, kind, getattr(sp, kind) - 1)
            ev = evaluate(build_station(brief, trial), brief)
            if all(c[3] for c in check_targets(ev, brief, margin)):
                sp, removed = trial, removed + 1
                break
        else:
            break
    return sp, removed


def design_station(brief, cost=None, max_iter=30, spec=None, trim=True):
    """Size a station for the brief: queueing start, then simulation-driven improvement until the targets are met or a
    site limit stops it.  ``spec`` starts the search from an existing design (used by the expansion plan)."""
    cost = cost or CostModel()
    spec = replace(spec) if spec is not None else analytic_start(brief)
    spec.vehicles_per_day = brief.vehicles_per_day
    history, notes = [], []
    if spec.n_dc + spec.n_ac == 0:
        spec.n_ac = 1
    if not _limits_ok(spec, brief):
        notes.append(f"the queueing start needs {spec.n_dc + spec.n_ac} outlets, above the site limit of {brief.site.max_outlets}: capped")
        scale = brief.site.max_outlets / (spec.n_dc + spec.n_ac)
        spec.n_dc, spec.n_ac = max(1 if spec.n_dc else 0, int(spec.n_dc * scale)), max(1 if spec.n_ac else 0, int(spec.n_ac * scale))
    feasible = False
    for _ in range(max_iter):
        st = build_station(brief, spec)
        ev = evaluate(st, brief)
        checks = check_targets(ev, brief)
        if all(c[3] for c in checks):
            feasible = True
            break
        if brief.site.budget and cost.capex(st) > brief.site.budget:
            notes.append(f"the capital cost {cost.capex(st):,.0f} exceeds the budget {brief.site.budget:,.0f}")
            break
        new, why = _improve(spec, ev, brief, cost)
        if new is None:
            notes.append(why)
            break
        history.append({"action": why, "spec": new})
        spec = new
    st = build_station(brief, spec)
    ev = evaluate(st, brief)
    checks = check_targets(ev, brief)
    feasible = all(c[3] for c in checks)
    if feasible and trim:
        spec, trimmed = _trim(spec, brief)
        if trimmed:
            notes.append(f"trimmed {trimmed} outlet(s) the queueing estimate over-provided (vehicles wait for an outlet rather than leave at once)")
        st = build_station(brief, spec)
        ev = evaluate(st, brief)
        checks = check_targets(ev, brief)
        feasible = all(c[3] for c in checks)
    items = cost.capex_items(st)
    capex = sum(items.values())
    if brief.site.budget and capex > brief.site.budget:
        feasible = False
        notes.append(f"over the budget by {capex - brief.site.budget:,.0f}")
    return Design(brief, spec, st, ev, checks, items, capex, cost.opex_year(st), feasible, history, notes, cost)


# ------------------------------------------------------------------------------------ expansion plan
@dataclass
class PlanYear:
    year: int
    vehicles: float
    n_dc: int
    n_ac: int
    dc_type: str
    transformer_kva: float
    ess_kwh: float
    capex: float                         # spent at the start of this year
    revenue: float
    running: float                       # energy, demand charge, maintenance and fees
    cash: float
    lost_pct: float
    met_pct: float
    action: str = ""
    ok: bool = True                      # service targets met this year


@dataclass
class Plan:
    staged: list
    upfront: list
    summary: dict
    brief: Brief
    cost: CostModel

    def to_text(self):
        cur = self.cost.currency
        rows = [f"Expansion plan over {len(self.staged)} years, demand growing {100 * self.summary['growth']:.1f} % per year, discount rate "
                f"{100 * self.cost.discount_rate:.1f} %", "", "Staged build-out (add capacity when the service targets need it)",
                f"{'year':>5}{'veh/day':>9}{'DC':>5}{'AC':>5}{'DC type':>9}{'tx kVA':>8}{'ESS kWh':>9}{'capex':>12}{'cash':>12}{'lost %':>8}{'met %':>7}  action"]
        for r in self.staged:
            rows.append(f"{r.year:>5}{r.vehicles:>9.0f}{r.n_dc:>5}{r.n_ac:>5}{r.dc_type:>9}{r.transformer_kva:>8.0f}{r.ess_kwh:>9.0f}"
                        f"{r.capex:>12,.0f}{r.cash:>12,.0f}{r.lost_pct:>8.1f}{r.met_pct:>7.1f}  {r.action}")
        rows += ["", "Build for the final year at once", f"{'year':>5}{'veh/day':>9}{'DC':>5}{'AC':>5}{'capex':>12}{'cash':>12}{'lost %':>8}{'met %':>7}"]
        for r in self.upfront:
            rows.append(f"{r.year:>5}{r.vehicles:>9.0f}{r.n_dc:>5}{r.n_ac:>5}{r.capex:>12,.0f}{r.cash:>12,.0f}{r.lost_pct:>8.1f}{r.met_pct:>7.1f}")
        s = self.summary
        rows += ["", f"{'':<28}{'staged':>14}{'upfront':>14}"]
        for key, label, fmt in (("npv", f"net present value ({cur})", "{:,.0f}"), ("irr", "internal rate of return (%)", "{:.1f}"),
                                ("payback", "payback (years)", "{:.1f}"), ("capex", f"total capital cost ({cur})", "{:,.0f}"),
                                ("lcoc", f"levelised cost of charging ({cur}/kWh)", "{:.3f}")):
            a, b = s["staged"][key], s["upfront"][key]
            f = lambda v: "n/a" if v is None else fmt.format(100 * v if key == "irr" else v)
            rows.append(f"{label:<28}{f(a):>14}{f(b):>14}")
        rows += ["", s["recommendation"]]
        return "\n".join(rows)


def _group_actions(history):
    """'add a AC11 parking post' three times becomes '3 x add a AC11 parking post'."""
    counts = {}
    for h in history:
        a = h["action"].split(" (")[0]
        counts[a] = counts.get(a, 0) + 1
    return "; ".join((f"{n} x " if n > 1 else "") + a for a, n in counts.items())


def _cash_row(design_or_station, ev, cost, capex_now, year, vehicles, spec, action="", ok=True):
    st = design_or_station
    k = cost.days_per_year
    running = (ev.energy_cost + ev.demand_charge) * k + cost.opex_year(st)
    revenue = ev.revenue * k
    return PlanYear(year, vehicles, spec.n_dc, spec.n_ac, spec.dc_type, st.transformer_kva(), spec.ess_kwh, capex_now, revenue, running,
                    revenue - running - capex_now, ev.lost_pct, ev.met_pct, action, ok)


def plan_expansion(brief, design=None, years=10, growth=0.08, cost=None):
    """Roadmap for ``years`` of demand growth.  *Staged*: start with a design for year 1 and expand when the targets
    fail.  *Upfront*: build for the final year's demand on day one.  Returns a Plan with the cash flows, NPV, IRR, payback."""
    cost = cost or (design.cost if design else CostModel())
    rate = cost.discount_rate
    brief = replace(brief, seeds=tuple(brief.seeds[:2]), dt_min=max(brief.dt_min, 3.0))     # year-by-year runs: two days, a coarser step
    d0 = design if design is not None else design_station(replace(brief, vehicles_per_day=brief.vehicles_per_day), cost)
    staged, spec = [], d0.spec
    capex_prev = d0.capex
    for y in range(1, years + 1):
        v = brief.vehicles_per_day * (1 + growth) ** (y - 1)
        by = replace(brief, vehicles_per_day=v)
        if y == 1:
            d = d0
            capex_now, action = d0.capex, "initial build"
        else:
            d = design_station(by, cost, spec=spec, trim=False)
            capex_now = max(0.0, d.capex - capex_prev)
            action = _group_actions(d.history)
            if not d.feasible:
                action = (action + "; " if action else "") + "targets NOT met"
        spec, capex_prev = d.spec, max(capex_prev, d.capex)
        staged.append(_cash_row(d.station, d.evaluation, cost, capex_now, y, v, d.spec, action, d.feasible))
    bn = replace(brief, vehicles_per_day=brief.vehicles_per_day * (1 + growth) ** (years - 1))
    big = design_station(bn, cost)
    upfront = []
    for y in range(1, years + 1):
        v = brief.vehicles_per_day * (1 + growth) ** (y - 1)
        by = replace(brief, vehicles_per_day=v)
        st = build_station(by, replace(big.spec, vehicles_per_day=v))
        ev = evaluate(st, by)
        upfront.append(_cash_row(st, ev, cost, big.capex if y == 1 else 0.0, y, v, big.spec, "build for the final year" if y == 1 else "",
                                 all(c[3] for c in check_targets(ev, by))))
    summary = {"growth": growth, "years": years}
    for name, rows in (("staged", staged), ("upfront", upfront)):
        # year 0 holds the initial build; later years carry their own expansion spending
        flows = [-rows[0].capex] + [r.revenue - r.running - (r.capex if i > 0 else 0.0) for i, r in enumerate(rows)]
        energy = [0.0] + [_year_energy(r, brief, cost) for r in rows]
        costs_ = [rows[0].capex] + [r.running + (r.capex if i > 0 else 0.0) for i, r in enumerate(rows)]
        summary[name] = {"flows": flows, "npv": npv(flows, rate), "irr": irr(flows), "payback": payback_years(flows),
                         "capex": sum(r.capex for r in rows), "lcoc": lcoc(costs_, energy, rate)}
    s, u = summary["staged"], summary["upfront"]
    better = "staging the build-out" if s["npv"] >= u["npv"] else "building for the final year at once"
    miss_s, miss_u = sum(1 for r in staged if not r.ok), sum(1 for r in upfront if not r.ok)
    summary["years_missing_targets"] = {"staged": miss_s, "upfront": miss_u}
    summary["recommendation"] = (f"Recommendation: {better} has the higher net present value "
                                 f"({max(s['npv'], u['npv']):,.0f} against {min(s['npv'], u['npv']):,.0f} {cost.currency}); "
                                 f"staging spends {s['capex']:,.0f} against {u['capex']:,.0f} in total capital.")
    if miss_s or miss_u:
        summary["recommendation"] += (f"\nWarning: the service targets are missed in {miss_s} of {years} staged years and {miss_u} of {years} upfront years: "
                                      f"the site limits (grid connection, storage, outlets) stop the station keeping up with the growth.")
    return Plan(staged, upfront, summary, brief, cost)


def _year_energy(row, brief, cost):
    """Energy delivered in a plan year (kWh), from the revenue and the sell price."""
    return row.revenue / max(brief.tariff.sell_per_kwh, 1e-9)


# ------------------------------------------------------------------------------------ sweeps and comparison
def sweep(brief, spec, param, values, cost=None):
    """Vary one spec field (or ``vehicles_per_day`` / ``import_limit_kw``) and tabulate service and cost."""
    cost = cost or CostModel()
    rows = []
    for v in values:
        sp = replace(spec)
        b = brief
        if param == "vehicles_per_day":
            b = replace(brief, vehicles_per_day=v)
            sp.vehicles_per_day = v
        elif param == "import_limit_kw":
            b = replace(brief, site=replace(brief.site, import_limit_kw=v))
        elif param == "ess_kwh":
            sp.ess_kwh, sp.ess_kw = v, v / 2.0
        else:
            setattr(sp, param, v)
        st = build_station(b, sp)
        ev = evaluate(st, b)
        capex = cost.capex(st)
        rows.append({"value": v, "lost %": ev.lost_pct, "met %": ev.met_pct, "wait min": ev.mean_wait_min, "peak kW": ev.peak_import_kw,
                     "capex": capex, "margin/yr": (ev.revenue - ev.energy_cost - ev.demand_charge) * cost.days_per_year - cost.opex_year(st),
                     "ok": all(c[3] for c in check_targets(ev, b))})
    return rows


def sweep_text(rows, param):
    head = f"{param:>14}{'lost %':>8}{'met %':>8}{'wait min':>10}{'peak kW':>9}{'capex':>12}{'margin/yr':>12}  targets"
    return "\n".join([head] + [f"{r['value']:>14g}{r['lost %']:>8.1f}{r['met %']:>8.1f}{r['wait min']:>10.1f}{r['peak kW']:>9.0f}"
                               f"{r['capex']:>12,.0f}{r['margin/yr']:>12,.0f}  {'met' if r['ok'] else 'not met'}" for r in rows])


def compare_options(brief, options, cost=None):
    """Evaluate named alternatives, each a dict of Spec overrides (e.g. {'with storage': {'ess_kwh': 300, 'ess_kw': 150}})."""
    cost = cost or CostModel()
    base = analytic_start(brief)
    out = []
    for name, over in options.items():
        sp = replace(base, **over)
        sp.vehicles_per_day = brief.vehicles_per_day
        st = build_station(brief, sp)
        ev = evaluate(st, brief)
        capex = cost.capex(st)
        margin = (ev.revenue - ev.energy_cost - ev.demand_charge) * cost.days_per_year - cost.opex_year(st)
        out.append({"option": name, "capex": capex, "margin/yr": margin, "payback": capex / margin if margin > 0 else None,
                    "lost %": ev.lost_pct, "met %": ev.met_pct, "peak kW": ev.peak_import_kw,
                    "ok": all(c[3] for c in check_targets(ev, brief))})
    return out


# ------------------------------------------------------------------------------------ export
def station_to_evs(st, brief=None):
    """The station as a ``.evs`` file (so a design can be hand-tuned and simulated with ``python -m openpe ev``)."""
    g, tx, t = st.grid, st.transformer, st.tariff
    lines = [f"# {st.name}: generated by openpe.ev.planning",
             f'station name="{st.name}" hours=24 policy={st.policy} ess_mode={st.ess_mode} vehicles={st.vehicles_per_day} '
             f"dc_share={st.dc_share:g} seed={st.seed}",
             f"grid kv={g.kv_mv:g} mva_sc={g.mva_sc:g} xr={g.xr:g}" + (f" limit_kw={g.limit_kw:g}" if g.limit_kw else "") + f" kv_lv={g.kv_lv:g}",
             f"transformer kva={tx.kva:g} count={st.transformers}",
             f"tariff peak={t.peak:g} shoulder={t.shoulder:g} off={t.off:g} demand={t.demand_per_kw_month:g} sell={t.sell_per_kwh:g} "
             f"peak_hours={t.peak_hours[0]:g}-{t.peak_hours[1]:g} off_hours={t.off_hours[0]:g}-{t.off_hours[1]:g}", ""]
    for cl in st.clusters:
        lines.append(f"cluster {cl.name} feeder_m={cl.feeder_m:g} cable_mm2={cl.cable.area_mm2:g} runs={cl.runs}")
        counts = {}
        for ct in cl.chargers:
            counts[ct.name] = counts.get(ct.name, 0) + 1
        lines += [f"charger {cl.name} type={n} count={c}" for n, c in counts.items()]
        if cl.ess:
            lines.append(f"ess {cl.name} kwh={cl.ess.kwh:g} kw={cl.ess.kw:g} soc={cl.ess.soc0:g}")
        if cl.pv:
            lines.append(f"pv {cl.name} kwp={cl.pv.kwp:g} cloud={cl.pv.cloud:g}")
    mix = st.mix or DEFAULT_MIX
    lines += ["", "fleet mix=" + ",".join(f"{k}:{v:g}" for k, v in mix.items()) + f" shape={st.fleet_shape} park_hours={st.park_hours:g}"]
    return "\n".join(lines) + "\n"


# ------------------------------------------------------------------------------------ plots
def plot_design(design, plan=None, sweep_rows=None, save=None, show=False, figsize=(12, 8)):
    """Four panels: service against the number of fast outlets, the capital cost by item, the cumulative cash of the staged
    and upfront plans, and the build-out roadmap."""
    from ..core.plotstyle import CURVES, style
    from .report import _figure, _finish
    with style():
        fig = _figure(show, figsize)
        ax = fig.subplots(2, 2)
        sp = design.spec
        a = ax[0, 0]
        if sweep_rows is None and sp.n_dc > 0:
            sweep_rows = sweep(design.brief, sp, "n_dc", [max(1, sp.n_dc + d) for d in range(-2, 3)], design.cost)
        if sweep_rows:
            xs = [r["value"] for r in sweep_rows]
            a.plot(xs, [r["lost %"] for r in sweep_rows], "o-", color=CURVES[1], label="vehicles lost (%)")
            a.axhline(design.brief.targets.max_lost_pct, color=CURVES[1], ls=":", lw=1)
            b = a.twinx()
            b.grid(False)
            b.spines["right"].set_visible(True)
            b.plot(xs, [r["capex"] / 1000 for r in sweep_rows], "s--", color=CURVES[0], label="capital cost (k)")
            b.set_ylabel("capital cost (thousand)")
            a.axvline(sp.n_dc, color="#6b7280", lw=1)
            a.set(title="Service against fast outlets", xlabel="number of DC outlets", ylabel="vehicles lost (%)")
            from matplotlib.ticker import MaxNLocator
            a.xaxis.set_major_locator(MaxNLocator(integer=True))
            a.set_ylim(0, a.get_ylim()[1] * 1.15)
            h1, l1 = a.get_legend_handles_labels()
            h2, l2 = b.get_legend_handles_labels()
            a.legend(h1 + h2, l1 + l2, loc="upper right")
        else:
            a.text(0.5, 0.5, "no fast outlets in this design", ha="center", transform=a.transAxes)
        a = ax[0, 1]
        items = {k: v for k, v in design.capex_items.items() if v > 0}
        names = list(items)[::-1]
        a.barh(names, [items[k] / 1000 for k in names], color=CURVES[0], alpha=0.85)
        a.set(title=f"Capital cost: {design.capex / 1000:,.0f} thousand", xlabel="thousand")
        a.grid(axis="y", visible=False)
        a = ax[1, 0]
        if plan is not None:
            yrs = list(range(0, len(plan.staged) + 1))
            for key, lab, col in (("staged", "staged", CURVES[0]), ("upfront", "upfront", CURVES[2])):
                flows = plan.summary[key]["flows"]
                disc = [f / (1 + plan.cost.discount_rate) ** y for y, f in enumerate(flows)]
                a.plot(yrs, np.cumsum(disc) / 1000, "o-", color=col, label=f"{lab} (NPV {plan.summary[key]['npv'] / 1000:,.0f}k)")
            a.axhline(0, color="#6b7280", lw=1)
            a.set(title="Cumulative discounted cash", xlabel="year", ylabel="thousand")
            a.legend(loc="upper left")
        else:
            a.text(0.5, 0.5, "run plan_expansion for the cash flow", ha="center", transform=a.transAxes)
        a = ax[1, 1]
        if plan is not None:
            y = [r.year for r in plan.staged]
            dc = np.array([r.n_dc for r in plan.staged])
            ac = np.array([r.n_ac for r in plan.staged])
            a.bar(y, dc, color=CURVES[0], label="DC outlets")
            a.bar(y, ac, bottom=dc, color=CURVES[3], label="AC outlets")
            a.set(title="Staged build-out", xlabel="year", ylabel="outlets")
            b = a.twinx()
            b.grid(False)
            b.spines["right"].set_visible(True)
            b.step(y, [r.transformer_kva for r in plan.staged], where="mid", color=CURVES[1], label="transformer kVA")
            b.plot(y, [r.vehicles for r in plan.staged], "--", color="#6b7280", label="vehicles/day")
            b.set_ylabel("kVA, vehicles per day")
            h1, l1 = a.get_legend_handles_labels()
            h2, l2 = b.get_legend_handles_labels()
            a.legend(h1 + h2, l1 + l2, loc="upper left", ncols=2)
            a.set_ylim(0, a.get_ylim()[1] * 1.5)
            b.set_ylim(0, b.get_ylim()[1] * 1.5)
        else:
            a.text(0.5, 0.5, "run plan_expansion for the roadmap", ha="center", transform=a.transAxes)
        fig.suptitle(f"{design.brief.name}: design" + (" and expansion plan" if plan else ""), fontsize=13, fontweight="bold")
        return _finish(fig, save, show)
