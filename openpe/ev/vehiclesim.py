"""Closed-loop vehicle simulation, uncertainty studies and the link to the charging-station simulation.

    from openpe.ev import vehiclesim, powertrain, drivecycle
    car = powertrain.EV.preset("sedan")
    r = vehiclesim.drive(car, drivecycle.urban(), headwind=5.0, t_amb=-5.0, driver=vehiclesim.Driver(aggressiveness=1.3))
    r.tracking_rms_kmh, r.max_pack_temp, r.cooling_kwh, r.trip.summary()

    mc = vehiclesim.monte_carlo(car, drivecycle.mixed(), n=200, seed=1)       # spread of consumption and range under uncertain mass, drag, weather, driving style
    mc.percentile("range_km", 10), mc.percentile("range_km", 90)

    veh = vehiclesim.vehicle_for_station(car, trip_km=180.0, speed_kmh=110.0, arrive_min=480.0, dwell_min=45.0)    # the SOC a trip leaves it at, ready for ev.simulate

What it adds to the quasi-static cycle model of :mod:`openpe.ev.powertrain`:

* a **driver model**: the cycle is a *target* speed; a PI controller with an acceleration limit (from the motor, the battery and a comfort limit scaled by ``aggressiveness``) follows it,
  so a weak vehicle falls behind on a hard cycle (speed error and lost distance are reported) instead of the cycle being imposed;
* **thermal management**: the pack heats with its losses and cools through a coolant loop whose chiller/heater power is drawn from the battery (thermostat with hysteresis), so hot weather and fast driving cost range;
* wind and altitude (air density), and the cabin load already in the powertrain model;
* **Monte Carlo** over mass, drag, rolling resistance, ambient temperature, wind and driver style;
* a bridge that turns a trip into a :class:`openpe.ev.vehicles.Vehicle` with the arrival state of charge the trip leaves, for the station simulation.

Limits: longitudinal dynamics only (no cornering or tyre slip), a lumped single-node pack temperature, a constant driver gain, and the thermal-system powers are generic.
"""
import math
from dataclasses import dataclass

import numpy as np

from . import powertrain
from .drivecycle import DriveCycle


@dataclass
class Driver:
    aggressiveness: float = 1.0          # scales the comfort acceleration / deceleration limits
    kp: float = 0.9                      # m/s^2 per m/s of speed error
    ki: float = 0.15
    a_comfort: float = 1.8               # m/s^2
    d_comfort: float = 2.2


@dataclass
class DriveResult:
    t: np.ndarray
    v_target: np.ndarray
    v: np.ndarray
    soc: np.ndarray
    pack_temp: np.ndarray
    trip: object                         # TripResult
    cooling_kwh: float
    distance_km: float
    distance_target_km: float

    @property
    def tracking_rms_kmh(self):
        return 3.6 * float(np.sqrt(np.mean((self.v - self.v_target) ** 2)))

    @property
    def lost_distance_km(self):
        return self.distance_target_km - self.distance_km

    @property
    def max_pack_temp(self):
        return float(self.pack_temp.max())


def _max_accel(car, v, pack, aux_kw, rho, headwind, grade, a_limit):
    """Largest acceleration (m/s^2) the vehicle can produce now: motor torque, battery power and tyre grip."""
    p = car.p
    w_m = max(v, 0.1) / p.wheel_radius * p.gear_ratio
    t_m = car.motor.max_torque(w_m)
    p_cap = (pack.max_discharge_power() - aux_kw) * 1000.0
    p_motor = t_m * w_m + car.motor.loss_w(t_m, w_m)
    if p_motor > p_cap > 0:
        t_m *= p_cap / p_motor
    f = min(t_m * p.gear_ratio * p.gear_eff / p.wheel_radius, p.mu_tyre * p.drive_wheel_load * p.mass_kg * powertrain.G)
    a = (f - car.road_force(v, 0.0, grade, headwind, rho)) / (p.mass_kg * p.rotating_mass_factor)
    return min(a, a_limit)


def drive(car, cycle, soc0=0.9, t_amb=25.0, headwind=0.0, altitude_m=0.0, driver=None, cooling=True, soc_min=0.05):
    """Follow ``cycle`` as a target with a driver model; returns :class:`DriveResult`."""
    d = driver or Driver()
    p, m = car.p, car.motor
    pack = car.new_pack(soc0, t_amb)
    dt = cycle.dt
    n = len(cycle.v)
    rho = powertrain.air_density(t_amb, altitude_m)
    aux_base = car.aux_power_kw(t_amb)
    v = np.zeros(n)
    soc, temp = np.zeros(n), np.zeros(n)
    pb = np.zeros(n)
    pw = np.zeros(n)
    integ = 0.0
    cooling_on = False
    e_cool = e_trac = e_regen = e_aux = e_fric = 0.0
    limited = 0.0
    a_up, a_dn = d.a_comfort * d.aggressiveness, d.d_comfort * d.aggressiveness
    vk = 0.0
    for k in range(n):
        tgt = cycle.v[k]
        # coolant loop: thermostat with 3 K hysteresis, heating below 10 C handled by the cabin / aux model
        if cooling:
            if pack.temp > 35.0:
                cooling_on = True
            elif pack.temp < 32.0:
                cooling_on = False
        p_cool = 0.6 + 0.12 * max(pack.temp - 35.0, 0.0) if cooling_on else 0.0
        aux_kw = aux_base + p_cool
        err = tgt - vk
        integ = float(np.clip(integ + err * dt, -5.0, 5.0))
        a_cmd = d.kp * err + d.ki * integ
        a_cmd = min(max(a_cmd, -a_dn), a_up)
        grade = cycle.grade[k]
        if a_cmd > 0:
            a_cmd = min(a_cmd, _max_accel(car, vk, pack, aux_kw, rho, headwind, grade, a_up))
        a_cmd = max(a_cmd, -vk / dt)                                              # cannot reverse
        vk = max(vk + a_cmd * dt, 0.0)
        v[k] = vk
        F = car.road_force(vk, a_cmd, grade, headwind, rho)
        pw[k] = F * vk / 1000.0
        if vk < 0.05 and abs(a_cmd) < 0.05:
            p_dc = 0.0
        else:
            t_m, w_m = car._motor_point(F, vk)
            if t_m >= 0:
                t_cap = m.max_torque(w_m)
                if t_m > t_cap:
                    t_m = t_cap
                    limited += dt
                p_dc = (t_m * w_m + m.loss_w(t_m, w_m)) / 1000.0
            else:
                t_reg = min(-t_m * p.regen_share, m.max_torque(w_m)) if vk * 3.6 >= p.regen_min_kmh else 0.0
                p_mech = t_reg * w_m / 1000.0
                if p_mech > p.regen_max_kw:
                    t_reg *= p.regen_max_kw / p_mech
                eta = m.efficiency(-t_reg, w_m) if t_reg > 0 else 0.0
                p_dc = -(t_reg * w_m * eta) / 1000.0
                e_fric += max(-(F * vk) / 1000.0 - t_reg * w_m / (p.gear_eff * 1000.0 if t_reg else 1.0), 0.0) * dt / 3600.0
        p_req = p_dc + aux_kw
        if p_req >= 0:
            got = -pack.charge(-p_req, dt / 3600.0)
            if got < p_req - 1e-6:
                limited += dt
            e_trac += max(p_dc, 0.0) * dt / 3600.0
            pb[k] = got
        else:
            taken = pack.charge(-p_req, dt / 3600.0)
            e_regen += taken * dt / 3600.0 + aux_kw * dt / 3600.0
            pb[k] = -taken
        e_aux += aux_base * dt / 3600.0
        e_cool += p_cool * dt / 3600.0
        soc[k], temp[k] = pack.soc, pack.temp
        if cooling_on:                                                             # the coolant loop removes heat in proportion to its power (COP about 2.5)
            pack.temp -= p_cool * 2.5 * 1000.0 * dt / pack.c_th
    dist = float(np.sum(v) * dt / 1000.0)
    net = float(np.sum(pb) * dt / 3600.0)
    trip = powertrain.TripResult(cycle.t, v, soc, pb, pw, dist, net, e_regen, e_fric, e_trac, e_aux + e_cool, limited, p.battery_kwh, soc_min, float(temp[-1]))
    return DriveResult(cycle.t, cycle.v, v, soc, temp, trip, e_cool, dist, cycle.distance_km)


@dataclass
class MonteCarloResult:
    samples: dict

    def percentile(self, name, q):
        return float(np.percentile(self.samples[name], q))

    def mean(self, name):
        return float(np.mean(self.samples[name]))

    def to_text(self):
        lines = [f"{len(self.samples['wh_per_km'])} samples"]
        for k, unit in (("wh_per_km", "Wh/km"), ("range_km", "km")):
            lines.append(f"  {k:<10} P10 {self.percentile(k, 10):7.1f}   P50 {self.percentile(k, 50):7.1f}   P90 {self.percentile(k, 90):7.1f} {unit}")
        return "\n".join(lines)


def monte_carlo(car, cycle, n=100, seed=1, t_amb=(0.0, 30.0), headwind_sd=2.0, mass_sd_kg=80.0, cd_sd=0.04, crr_sd=0.0008, aggressiveness=(0.8, 1.4), soc0=0.9):
    """Spread of consumption and range under uncertain conditions: ambient temperature uniform in ``t_amb`` (C), Gaussian headwind, mass, drag area and rolling resistance,
    driver aggressiveness uniform in its range.  Seeded and reproducible."""
    from dataclasses import replace
    rng = np.random.default_rng(seed)
    out = {k: [] for k in ("wh_per_km", "range_km", "regen_fraction", "t_amb", "headwind", "mass_kg")}
    for _ in range(n):
        base = car.p
        p = replace(base, mass_kg=max(base.mass_kg + rng.normal(0, mass_sd_kg), 500.0), cd_a=base.cd_a * (1 + rng.normal(0, cd_sd)),
                    crr=max(base.crr + rng.normal(0, crr_sd), 0.003))
        v = powertrain.EV(p, car.motor)
        ta = float(rng.uniform(*t_amb))
        hw = float(rng.normal(0, headwind_sd))
        r = drive(v, cycle, soc0=soc0, t_amb=ta, headwind=hw, driver=Driver(aggressiveness=float(rng.uniform(*aggressiveness))))
        out["wh_per_km"].append(r.trip.wh_per_km)
        out["range_km"].append(r.trip.range_km)
        out["regen_fraction"].append(r.trip.regen_fraction)
        out["t_amb"].append(ta)
        out["headwind"].append(hw)
        out["mass_kg"].append(p.mass_kg)
    return MonteCarloResult({k: np.array(v) for k, v in out.items()})


def vehicle_for_station(car, trip_km, speed_kmh=100.0, soc_depart=0.9, arrive_min=480.0, dwell_min=60.0, soc_target=0.8, fast=True, patience_min=20.0,
                        grade_percent=0.0, t_amb=25.0, vid=0):
    """A :class:`openpe.ev.vehicles.Vehicle` for the station simulator whose arrival SOC is what this trip leaves (steady-speed consumption of the powertrain model)."""
    from .vehicles import Vehicle, VehicleType
    energy = car.cruise_consumption(speed_kmh, grade_percent, t_amb) * trip_km / 1000.0
    soc_arr = soc_depart - energy / car.p.battery_kwh
    if soc_arr < 0.0:
        raise ValueError(f"a {trip_km:g} km trip at {speed_kmh:g} km/h needs {energy:.0f} kWh, more than the battery holds")
    vt = VehicleType(car.p.name, car.p.battery_kwh, car.p.battery_cells, max_dc_kw=150.0, max_ac_kw=11.0, c_rate=1.5)
    return Vehicle(vid, vt, arrive_min, dwell_min, soc_arr, max(soc_target, soc_arr), fast, patience_min)
