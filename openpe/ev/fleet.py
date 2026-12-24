"""Depot / fleet simulation: scheduled routes, charge scheduling under a site power limit, tariffs and vehicle-to-grid.

    from openpe.ev import fleet, powertrain
    car = powertrain.EV.preset("van")
    vans = [fleet.FleetVehicle(f"van{i}", car, route_km=120 + 8 * i, depart_h=6.0 + 0.25 * i, return_h=17.0) for i in range(12)]
    depot = fleet.Depot(vans, chargers=8, charger_kw=11.0, site_limit_kw=60.0, tariff=fleet.Tariff())
    res = depot.simulate(days=3, policy="valley")                 # "asap" | "valley" | "v2g"
    print(res.to_text())

Every vehicle drives its route each day (energy from the powertrain model at ``route_speed_kmh``, taken from the pack as it leaves and returns) and plugs in on return if a charger is free
(first come, first served; vehicles with the earliest departure get a charger first).  Policies:

* ``asap``    charge at full power as soon as plugged in (limited by chargers, the site limit and the pack);
* ``valley``  spread the energy each vehicle still needs over the hours before its departure, charging in the cheapest tariff hours first, so the site peak and the bill fall;
* ``optimal`` a receding-horizon linear program (scipy HiGHS) over all plugged vehicles: it minimises the energy cost plus the peak-demand charge while delivering every vehicle's energy before its
              departure within the site limit and each charger's rating; it is re-solved every 30 minutes and whenever a vehicle plugs in or leaves, and falls back to charging as soon as possible
              if a vehicle's need cannot be met (the unmet energy is penalised, not forbidden);
* ``v2g``     as ``valley``, and during the evening peak (tariff peak hours) vehicles with spare energy beyond the next day's route plus a reserve discharge to the site, up to
              ``v2g_kw`` each, which cuts the grid peak; the discharge costs battery throughput (ageing is reported as equivalent full cycles).

Results: the site load profile, peak demand, energy, cost (energy plus a demand charge), vehicles not ready at departure (state of charge too low for the route), battery throughput.
A time step of 5 minutes; the pack's own charge limits (C-rate, taper, temperature) apply.  Not modelled: charger faults, queueing for chargers beyond first-come order, depot traffic.
"""
import math
from dataclasses import dataclass, field

import numpy as np

from .powertrain import EV


@dataclass
class Tariff:
    """Energy price by hour of day (currency / kWh) and a demand charge on the monthly peak (currency / kW, applied pro rata to the simulated days)."""
    offpeak: float = 0.12
    midpeak: float = 0.20
    peak: float = 0.38
    peak_hours: tuple = (17, 21)
    off_hours: tuple = (22, 6)
    demand_per_kw_month: float = 12.0

    def price(self, hour):
        h = hour % 24
        if self.peak_hours[0] <= h < self.peak_hours[1]:
            return self.peak
        a, b = self.off_hours
        if (h >= a or h < b) if a > b else (a <= h < b):
            return self.offpeak
        return self.midpeak

    def is_peak(self, hour):
        return self.peak_hours[0] <= hour % 24 < self.peak_hours[1]


@dataclass
class FleetVehicle:
    name: str
    car: EV
    route_km: float
    depart_h: float
    return_h: float
    route_speed_kmh: float = 60.0
    soc0: float = 0.9
    soc_reserve: float = 0.15

    def route_energy_kwh(self):
        return self.car.cruise_consumption(self.route_speed_kmh) * self.route_km / 1000.0 * 1.12      # 12 % for stops and traffic


@dataclass
class DepotResult:
    t_h: np.ndarray
    load_kw: np.ndarray                # site import (positive) / export (negative)
    ev_kw: np.ndarray                  # net charging power of the fleet
    energy_kwh: float
    cost: float
    peak_kw: float
    not_ready: list                    # (vehicle, day) pairs that left below the energy the route needs
    throughput_kwh: float
    v2g_kwh: float
    policy: str
    days: int
    soc_depart: dict = field(default_factory=dict)
    stored_delta_kwh: float = 0.0       # change in the energy stored in the fleet's packs over the run (charging deferred past the end shows as negative)

    def to_text(self):
        return (f"policy {self.policy}, {self.days} day(s): peak {self.peak_kw:.0f} kW, grid energy {self.energy_kwh:.0f} kWh, cost {self.cost:.0f}, "
                f"V2G export {self.v2g_kwh:.0f} kWh, fleet storage change {self.stored_delta_kwh:+.0f} kWh, battery throughput {self.throughput_kwh:.0f} kWh, "
                + (f"{len(self.not_ready)} departure(s) not ready" if self.not_ready else "all departures ready"))


class Depot:
    def __init__(self, vehicles, chargers, charger_kw=11.0, site_limit_kw=None, tariff=None, v2g_kw=7.0, base_load_kw=0.0, charger_eff=0.94):
        self.vehicles = list(vehicles)
        self.chargers, self.charger_kw = int(chargers), float(charger_kw)
        self.site_limit = site_limit_kw
        self.tariff = tariff or Tariff()
        self.v2g_kw = float(v2g_kw)
        self.base_load = float(base_load_kw)
        self.eff = float(charger_eff)

    def simulate(self, days=2, policy="asap", dt_min=5.0):
        if policy not in ("asap", "valley", "v2g", "optimal"):
            raise ValueError("policy must be 'asap', 'valley', 'v2g' or 'optimal'")
        dt = dt_min / 60.0
        n = int(days * 24 / dt)
        packs = {v.name: v.car.new_pack(v.soc0) for v in self.vehicles}
        away = {v.name: False for v in self.vehicles}
        done = set()                    # charged to its target: unplugged so the charger is free for another vehicle
        plugged = {}
        ev_kw = np.zeros(n)
        load = np.zeros(n)
        not_ready, soc_dep = [], {}
        throughput = v2g_export = 0.0
        stored0 = sum(p.energy_kwh() for p in packs.values())
        t_axis = np.arange(n) * dt
        plan_state = {"key": None, "k0": 0, "plan": {}}
        for k in range(n):
            t = k * dt
            day, h = int(t // 24), t % 24
            # departures and returns
            for v in self.vehicles:
                pk = packs[v.name]
                if not away[v.name] and v.depart_h <= h < v.depart_h + dt:
                    need = v.route_energy_kwh()
                    ok = pk.energy_kwh() - need >= v.soc_reserve * pk.capacity_kwh * 0.5
                    soc_dep[(v.name, day)] = pk.soc
                    if not ok:
                        not_ready.append((v.name, day))
                    pk.soc = max(pk.soc - need / pk.capacity_kwh, 0.0)           # the route drains the pack
                    away[v.name] = True
                    plugged.pop(v.name, None)
                    done.discard(v.name)
                elif away[v.name] and v.return_h <= h < v.return_h + dt:
                    away[v.name] = False
            # plug in on return, first come first served by earliest next departure
            free = self.chargers - len(plugged)
            for v in sorted((x for x in self.vehicles if not away[x.name] and x.name not in plugged and x.name not in done), key=lambda x: x.depart_h):
                if free <= 0:
                    break
                if h >= v.return_h or h < v.depart_h:
                    plugged[v.name] = v
                    free -= 1
            price_now = self.tariff.price(h)
            waiting = any(not away[x.name] and x.name not in plugged and x.name not in done and (h >= x.return_h or h < x.depart_h) for x in self.vehicles)
            requests = {}
            if policy == "optimal":
                plan_state = self._replan(plan_state, k, t, h, plugged, packs, dt)
            for name, v in plugged.items():
                pk = packs[name]
                target_kwh = min(v.route_energy_kwh() + v.soc_reserve * pk.capacity_kwh + 0.05 * pk.capacity_kwh, 0.95 * pk.capacity_kwh)
                need = max(target_kwh - pk.energy_kwh(), 0.0)
                if need <= 1e-6 and (policy != "v2g" or waiting):
                    done.add(name)
                    continue
                hours_left = (v.depart_h - h) % 24 if v.depart_h != h else 24.0
                hours_left = max(hours_left, dt)
                p_max = min(self.charger_kw, pk.max_charge_power() / self.eff)
                if policy == "asap":
                    p = p_max if need > 1e-6 else 0.0
                elif policy == "optimal":
                    row = plan_state["plan"].get(name)
                    j = k - plan_state["k0"]
                    p = min(p_max, float(row[j])) if row is not None and j < len(row) and need > 1e-6 else 0.0
                else:
                    # cheapest hours first: charge now only if this hour is among the cheapest enough to deliver the energy before departure
                    slots = int(math.ceil(hours_left / dt))
                    prices = [self.tariff.price((h + i * dt) % 24) for i in range(slots)]
                    n_need = int(math.ceil(need / max(p_max * self.eff * dt, 1e-9)))
                    rank = sorted(prices)[:min(n_need, slots)]
                    cutoff = rank[-1] if rank else -1.0
                    urgent = n_need >= slots
                    p = p_max if need > 1e-6 and (price_now <= cutoff + 1e-12 or urgent) else 0.0
                requests[name] = (v, p, need)
            for name in done:
                plugged.pop(name, None)
            # v2g export during peak hours from vehicles with spare energy
            exports = {}
            if policy == "v2g" and self.tariff.is_peak(h):
                for name, v in plugged.items():
                    pk = packs[name]
                    spare = pk.energy_kwh() - (v.route_energy_kwh() + v.soc_reserve * pk.capacity_kwh + 0.10 * pk.capacity_kwh)
                    if spare > 0.5:
                        exports[name] = min(self.v2g_kw, spare / dt, pk.max_discharge_power())
                        requests[name] = (v, 0.0, 0.0)
            # site limit: scale the charging requests
            total_req = sum(p for _, p, _ in requests.values())
            cap = None if self.site_limit is None else max(self.site_limit - self.base_load + sum(exports.values()) * self.eff, 0.0)
            scale = 1.0 if cap is None or total_req <= cap or total_req == 0 else cap / total_req
            net = 0.0
            for name, (v, p, _) in requests.items():
                p *= scale
                if p > 0:
                    got = packs[name].charge(p * self.eff, dt)
                    net += got / self.eff
                    throughput += got * dt
            for name, p in exports.items():
                got = -packs[name].charge(-p, dt)
                net -= got * self.eff
                v2g_export += got * self.eff * dt
                throughput += got * dt
            ev_kw[k] = net
            load[k] = net + self.base_load
        # settle: the site pays for energy imported at the hourly price and for the peak (exports are credited at the same price)
        price = np.array([self.tariff.price(x % 24) for x in t_axis])
        energy_cost = float(np.sum(load * price * dt))
        peak = float(load.max())
        cost = energy_cost + peak * self.tariff.demand_per_kw_month * days / 30.0
        return DepotResult(t_axis, load, ev_kw, float(np.sum(np.maximum(load, 0.0)) * dt), cost, peak, not_ready, throughput, v2g_export, policy, days, soc_dep,
                           sum(p.energy_kwh() for p in packs.values()) - stored0)

    def _replan(self, st, k, t, h, plugged, packs, dt):
        """Receding-horizon LP: cheapest schedule (energy + peak charge) that delivers every plugged vehicle's remaining need before departure."""
        try:
            from scipy.optimize import linprog
        except ImportError as exc:
            raise ImportError("the 'optimal' policy needs scipy: pip install 'openpe[optimize]'") from exc
        key = (tuple(sorted(plugged)), k // 6)               # event (set of plugged vehicles) or every 30 minutes
        if key == st["key"]:
            return st
        st = {"key": key, "k0": k, "plan": {}}
        names = sorted(plugged)
        if not names:
            return st
        step = 3                                              # 15-minute planning slots
        slot_h = dt * step
        info = []
        for name in names:
            v = plugged[name]
            pk = packs[name]
            target = min(v.route_energy_kwh() + v.soc_reserve * pk.capacity_kwh + 0.05 * pk.capacity_kwh, 0.95 * pk.capacity_kwh)
            need = max(target - pk.energy_kwh(), 0.0) / self.eff
            hours = (v.depart_h - h) % 24 or 24.0
            info.append((name, need, int(math.ceil(hours / slot_h)), min(self.charger_kw, pk.max_charge_power() / self.eff)))
        horizon = max(i[2] for i in info)
        nv = len(info)
        # variables: p[v, s] (nv*horizon), peak (1), unmet[v] (nv)
        n_p = nv * horizon
        c = np.zeros(n_p + 1 + nv)
        for vi in range(nv):
            for s_ in range(horizon):
                c[vi * horizon + s_] = self.tariff.price((h + s_ * slot_h) % 24) * slot_h
        c[n_p] = self.tariff.demand_per_kw_month / 30.0
        c[n_p + 1:] = 10.0                                    # unmet energy costs far more than any tariff
        a_ub, b_ub = [], []
        for s_ in range(horizon):                             # site limit and peak definition: base + sum p <= peak
            row = np.zeros(len(c))
            for vi in range(nv):
                row[vi * horizon + s_] = 1.0
            r2 = row.copy()
            r2[n_p] = -1.0
            a_ub.append(r2)
            b_ub.append(-self.base_load)
            if self.site_limit is not None:
                a_ub.append(row)
                b_ub.append(max(self.site_limit - self.base_load, 0.0))
        a_eq, b_eq = [], []
        bounds = []
        for vi, (name, need, slots, pmax) in enumerate(info):
            row = np.zeros(len(c))
            row[vi * horizon:vi * horizon + horizon] = slot_h
            row[n_p + 1 + vi] = 1.0                           # delivered + unmet = need
            a_eq.append(row)
            b_eq.append(need)
            for s_ in range(horizon):
                bounds.append((0.0, pmax if s_ < slots else 0.0))
        bounds += [(0.0, None)] + [(0.0, None)] * nv
        res = linprog(c, A_ub=np.array(a_ub), b_ub=b_ub, A_eq=np.array(a_eq), b_eq=b_eq, bounds=bounds, method="highs")
        if res.status == 0:
            for vi, (name, *_rest) in enumerate(info):
                row = res.x[vi * horizon:(vi + 1) * horizon]
                st["plan"][name] = np.repeat(row, step)
        return st

    def compare(self, days=2, policies=("asap", "valley", "v2g")):
        return {p: self.simulate(days, p) for p in policies}


__all__ = ["Tariff", "FleetVehicle", "Depot", "DepotResult"]
