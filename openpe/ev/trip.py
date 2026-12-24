"""Route energy and charging-stop planner.

    from openpe.ev import trip, powertrain
    car = powertrain.EV.preset("sedan")
    route = [trip.Segment(120, 110), trip.Segment(30, 60, grade_percent=3), trip.Segment(250, 120)]      # km, km/h, slope
    stops = [trip.Charger(140, 150, "Plaza"), trip.Charger(320, 250, "Hub"), trip.Charger(390, 50, "Roadside")]
    plan = trip.plan_trip(car, route, stops, soc0=0.9)
    print(plan.to_text())          # stops, charge times, total time, energy

Energy per segment is the steady-speed consumption of the vehicle model (:meth:`EV.cruise_consumption`) at that speed and slope (acceleration and traffic are not included: add a margin with
``soc_reserve``).  The planner is greedy: it drives to the farthest charger it can reach with the reserve, and at a charger takes just enough energy to reach the next useful stop (or the
destination) with a ``margin``, never above ``soc_charge_max``; charging follows the pack's own charge curve and the charger's power (:class:`openpe.ev.battery.BatteryPack`, with the
C-rate, voltage and taper limits), so a 350 kW charger does not charge a 150 kW car faster.  If a leg cannot be covered even from a full charge the plan raises ``ValueError``.
"""
from dataclasses import dataclass, field


@dataclass
class Segment:
    distance_km: float
    speed_kmh: float
    grade_percent: float = 0.0


@dataclass
class Charger:
    position_km: float
    power_kw: float
    name: str = ""


@dataclass
class Event:
    kind: str                      # "charge" | "arrive"
    position_km: float
    name: str = ""
    soc_arrive: float = 0.0
    soc_depart: float = 0.0
    minutes: float = 0.0
    kwh: float = 0.0


@dataclass
class TripPlan:
    events: list
    drive_minutes: float
    charge_minutes: float
    overhead_minutes: float
    energy_kwh: float
    distance_km: float
    soc_arrive: float

    @property
    def total_minutes(self):
        return self.drive_minutes + self.charge_minutes + self.overhead_minutes

    @property
    def stops(self):
        return [e for e in self.events if e.kind == "charge"]

    @property
    def average_speed_kmh(self):
        return self.distance_km / (self.total_minutes / 60.0)

    def to_text(self):
        lines = [f"{self.distance_km:.0f} km in {self.total_minutes / 60:.2f} h (driving {self.drive_minutes / 60:.2f} h, charging {self.charge_minutes / 60:.2f} h, "
                 f"{len(self.stops)} stop(s)), {self.energy_kwh:.0f} kWh from the battery, arrival at {100 * self.soc_arrive:.0f} % SOC"]
        for e in self.events:
            if e.kind == "charge":
                lines.append(f"  km {e.position_km:6.0f}  {e.name or 'charger':<10} arrive {100 * e.soc_arrive:4.0f} %  charge to {100 * e.soc_depart:3.0f} %  {e.minutes:5.1f} min  {e.kwh:5.1f} kWh")
        return "\n".join(lines)


def charge_time_minutes(ev, soc_from, soc_to, power_kw, t_amb=25.0, dt_s=30.0):
    """Minutes and energy (kWh) to go from ``soc_from`` to ``soc_to`` on a charger of ``power_kw`` with the pack's own limits."""
    pack = ev.new_pack(soc_from, t_amb)
    t = e = 0.0
    while pack.soc < soc_to - 1e-6 and t < 24 * 3600:
        p = min(power_kw, pack.max_charge_power())
        if p <= 1e-6:
            raise ValueError("the pack cannot accept charge at this temperature / state")
        step = min(dt_s, (soc_to - pack.soc) * pack.capacity_kwh / p * 3600.0 + 1e-3)
        got = pack.charge(p, step / 3600.0)
        e += got * step / 3600.0
        t += step
    return t / 60.0, e


def plan_trip(ev, segments, chargers, soc0=0.9, soc_reserve=0.10, soc_charge_max=0.80, margin=0.05, t_amb=25.0, overhead_min=4.0):
    cap = ev.p.battery_kwh
    # cumulative distance, energy and time at every segment boundary; piecewise-linear between them
    bounds, kwh_at, min_at = [0.0], [0.0], [0.0]
    for s in segments:
        wh_km = ev.cruise_consumption(s.speed_kmh, s.grade_percent, t_amb)
        bounds.append(bounds[-1] + s.distance_km)
        kwh_at.append(kwh_at[-1] + wh_km * s.distance_km / 1000.0)
        min_at.append(min_at[-1] + s.distance_km / s.speed_kmh * 60.0)
    total = bounds[-1]

    def energy_to(x):
        return float(_interp(x, bounds, kwh_at))

    def minutes_to(x):
        return float(_interp(x, bounds, min_at))

    stops_sorted = sorted((c for c in chargers if 0 < c.position_km < total), key=lambda c: c.position_km)
    pos, soc = 0.0, soc0
    events, charge_min, charge_kwh_total, overhead = [], 0.0, 0.0, 0.0
    drive_energy = 0.0
    while True:
        need_dest = (energy_to(total) - energy_to(pos)) / cap
        if soc - need_dest >= soc_reserve - 1e-9:
            drive_energy += energy_to(total) - energy_to(pos)
            soc -= need_dest
            pos = total
            break
        reach = [c for c in stops_sorted if c.position_km > pos + 1e-9 and soc - (energy_to(c.position_km) - energy_to(pos)) / cap >= soc_reserve - 1e-9]
        if not reach:
            raise ValueError(f"no charger can be reached from km {pos:.0f} with {100 * soc:.0f} % SOC and a {100 * soc_reserve:.0f} % reserve")
        # farthest reachable charger that still lets the next leg be covered from a charge to soc_charge_max
        chosen = None
        for c in reversed(reach):
            nxt = [d for d in stops_sorted if d.position_km > c.position_km]
            horizon = nxt[0].position_km if nxt else total
            leg = (energy_to(horizon) - energy_to(c.position_km)) / cap
            if soc_charge_max - leg >= soc_reserve + margin - 1e-9 or horizon == total and soc_charge_max - leg >= soc_reserve:
                chosen = c
                break
        if chosen is None:
            chosen = reach[-1]
        used = energy_to(chosen.position_km) - energy_to(pos)
        drive_energy += used
        soc_arr = soc - used / cap
        pos = chosen.position_km
        nxt = [d for d in stops_sorted if d.position_km > pos]
        # charge just enough to reach the destination, or otherwise the farthest next charger within one full charge
        target_pos = total
        need = (energy_to(total) - energy_to(pos)) / cap + soc_reserve + margin
        if need > soc_charge_max:
            options = [d for d in nxt if (energy_to(d.position_km) - energy_to(pos)) / cap + soc_reserve + margin <= soc_charge_max]
            if options:
                target_pos = options[-1].position_km
                need = (energy_to(target_pos) - energy_to(pos)) / cap + soc_reserve + margin
            else:
                need = soc_charge_max
                if (energy_to(nxt[0].position_km if nxt else total) - energy_to(pos)) / cap + soc_reserve > soc_charge_max:
                    raise ValueError(f"the leg after km {pos:.0f} is longer than one charge allows")
        soc_to = min(max(need, soc_arr), soc_charge_max, 1.0)
        if soc_to > soc_arr + 1e-6:
            minutes, kwh = charge_time_minutes(ev, soc_arr, soc_to, chosen.power_kw, t_amb)
        else:
            minutes, kwh = 0.0, 0.0
        events.append(Event("charge", pos, chosen.name, soc_arr, soc_to, minutes, kwh))
        charge_min += minutes
        charge_kwh_total += kwh
        overhead += overhead_min
        soc = soc_to
        stops_sorted = [d for d in stops_sorted if d.position_km > pos]
        if target_pos == total and not stops_sorted and (energy_to(total) - energy_to(pos)) / cap > soc - soc_reserve + 1e-9:
            raise ValueError("the destination cannot be reached")
    events.append(Event("arrive", total, "destination", soc_arrive := soc))
    return TripPlan(events, minutes_to(total), charge_min, overhead, drive_energy, total, soc_arrive)


def _interp(x, xs, ys):
    for k in range(1, len(xs)):
        if x <= xs[k] + 1e-12:
            f = 0.0 if xs[k] == xs[k - 1] else (x - xs[k - 1]) / (xs[k] - xs[k - 1])
            return ys[k - 1] + f * (ys[k] - ys[k - 1])
    return ys[-1]


__all__ = ["Segment", "Charger", "Event", "TripPlan", "plan_trip", "charge_time_minutes"]
