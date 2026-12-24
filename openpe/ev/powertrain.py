"""Electric-vehicle powertrain and energy-consumption model: road load, driveline, traction motor and inverter, battery, regeneration, range.

    from openpe.ev import powertrain, drivecycle
    car = powertrain.EV.preset("sedan")
    res = car.simulate(drivecycle.mixed(), soc0=0.9)
    res.wh_per_km, res.range_km, res.regen_fraction, res.soc[-1], res.power_limited_s
    car.cruise_consumption(110)                       # Wh/km at steady 110 km/h, flat road
    car.acceleration_time(0, 100)                     # s, limited by torque, power and tyre grip

Forward-facing quasi-static model at the cycle's time step: the speed trace gives the traction force (inertia with a rotating-mass factor, rolling resistance, aerodynamic drag, grade),
the driveline turns it into motor torque and speed, the motor map (:mod:`openpe.ev.motormap`) gives the electrical power including inverter and motor losses, and the battery
(:class:`openpe.ev.battery.BatteryPack`, a state-of-charge dependent open-circuit voltage behind a resistance, with power, voltage and thermal limits) supplies it.  Braking is blended:
the motor regenerates up to its envelope, a configurable share of the braking torque, a regeneration power cap and the battery's charge-acceptance limit (and not below ``regen_min_kmh``);
the remainder is friction braking.  Auxiliary loads (and an optional thermal-management load that rises with cold or hot ambient temperature) draw from the battery continuously.

What it does not model: transient motor / inverter dynamics, gear shifts (single fixed ratio), tyre slip beyond a traction limit in the acceleration test, wind, battery ageing within a cycle.
Defaults of the presets are typical of each class and meant for studies and teaching: replace them with data for a real vehicle.
"""
import math
from dataclasses import dataclass, field, replace

import numpy as np

from .battery import BatteryPack
from .motormap import TractionMotor

G = 9.80665
RHO_AIR = 1.2


def air_density(t_c=20.0, altitude_m=0.0):
    """Air density (kg/m^3) from ambient temperature and altitude (standard-atmosphere pressure)."""
    p = 101325.0 * (1.0 - 2.25577e-5 * altitude_m) ** 5.25588
    return p / (287.05 * (t_c + 273.15))


@dataclass
class EVParams:
    name: str
    mass_kg: float                    # kerb mass plus driver and load
    cd_a: float                       # drag coefficient x frontal area (m^2)
    crr: float                        # rolling-resistance coefficient
    wheel_radius: float               # m
    gear_ratio: float                 # motor revolutions per wheel revolution
    gear_eff: float = 0.97
    rotating_mass_factor: float = 1.04
    battery_kwh: float = 60.0
    battery_cells: int = 96
    motor: str = "pmsm-100kW"
    aux_kw: float = 0.5
    regen_share: float = 0.6          # share of the braking effort the motor is asked to take (rest is friction)
    regen_max_kw: float = 60.0
    regen_min_kmh: float = 5.0
    drive_wheel_load: float = 0.5     # share of the weight on the driven axle (for the traction limit)
    mu_tyre: float = 0.9
    thermal_kw_hot: float = 0.04      # extra thermal-management power per kelvin above 25 C ambient
    thermal_kw_cold: float = 0.10     # per kelvin below 15 C (cabin heating dominates in the cold)


PRESETS = {
    "compact": EVParams("compact", 1450.0, 0.62, 0.0092, 0.30, 9.4, battery_kwh=42.0, motor="pmsm-50kW", aux_kw=0.4, regen_max_kw=40.0),
    "sedan": EVParams("sedan", 1850.0, 0.66, 0.0090, 0.33, 9.0, battery_kwh=75.0, motor="pmsm-100kW", aux_kw=0.5, regen_max_kw=60.0),
    "suv": EVParams("suv", 2350.0, 0.80, 0.0100, 0.36, 9.0, battery_kwh=100.0, battery_cells=192, motor="pmsm-200kW", aux_kw=0.6, regen_max_kw=90.0),
    "van": EVParams("van", 2600.0, 1.05, 0.0105, 0.34, 10.5, battery_kwh=80.0, motor="pmsm-100kW", aux_kw=0.6, regen_max_kw=60.0),
}


@dataclass
class TripResult:
    t: np.ndarray
    v: np.ndarray
    soc: np.ndarray
    p_batt_kw: np.ndarray             # positive = discharging
    p_wheel_kw: np.ndarray
    distance_km: float
    energy_kwh: float                 # net battery energy used
    regen_kwh: float                  # energy returned to the battery by regeneration
    friction_kwh: float               # braking energy lost in the friction brakes
    traction_kwh: float               # battery energy spent on traction (before regeneration)
    aux_kwh: float
    power_limited_s: float            # seconds in which the demanded power could not be delivered
    capacity_kwh: float
    soc_min: float = 0.05
    temp_end: float = 25.0

    @property
    def wh_per_km(self):
        return 1000.0 * self.energy_kwh / max(self.distance_km, 1e-9)

    @property
    def range_km(self):
        """Distance on the usable capacity (down to ``soc_min``) at this consumption, starting from the initial SOC."""
        usable = (self.soc[0] - self.soc_min) * self.capacity_kwh
        return usable / (self.wh_per_km / 1000.0)

    @property
    def regen_fraction(self):
        """Share of the traction energy recovered by regeneration."""
        return self.regen_kwh / max(self.traction_kwh, 1e-9)

    def summary(self):
        return (f"{self.distance_km:.1f} km, {self.wh_per_km:.0f} Wh/km, range {self.range_km:.0f} km, regeneration recovers {100 * self.regen_fraction:.0f} % of traction energy, "
                f"SOC {100 * self.soc[0]:.0f} -> {100 * self.soc[-1]:.0f} %"
                + (f", power-limited for {self.power_limited_s:.0f} s" if self.power_limited_s else ""))


class EV:
    def __init__(self, params, motor=None):
        self.p = params
        self.motor = motor or TractionMotor.preset(params.motor)

    @classmethod
    def preset(cls, name, **overrides):
        try:
            p = PRESETS[name]
        except KeyError:
            raise KeyError(f"unknown vehicle {name!r}; presets: {', '.join(PRESETS)}") from None
        return cls(replace(p, **overrides) if overrides else p)

    def new_pack(self, soc=0.9, t_amb=25.0):
        p = self.p
        return BatteryPack(p.battery_kwh, p.battery_cells, soc, c_rate=1.5, discharge_c_rate=3.0, t_amb=t_amb)

    # ------------------------------------------------------------------------------------------ road load
    def road_force(self, v, a=0.0, grade=0.0, headwind=0.0, rho=RHO_AIR):
        """Traction force at the wheels (N) for speed ``v`` (m/s), acceleration ``a``, slope ``grade`` (rad), headwind (m/s, negative = tailwind) and air density ``rho``."""
        p = self.p
        roll = p.mass_kg * G * p.crr * math.cos(grade) if v > 0.01 or a > 0 else 0.0
        return (p.mass_kg * p.rotating_mass_factor * a + roll + 0.5 * rho * p.cd_a * (v + headwind) * abs(v + headwind) + p.mass_kg * G * math.sin(grade))

    def _motor_point(self, force, v):
        """(motor torque (N m, + motoring), motor speed (rad/s)) for a wheel force and speed."""
        p = self.p
        t_wheel = force * p.wheel_radius
        w_m = v / p.wheel_radius * p.gear_ratio
        t_m = t_wheel / (p.gear_ratio * p.gear_eff) if t_wheel >= 0 else t_wheel * p.gear_eff / p.gear_ratio
        return t_m, w_m

    def aux_power_kw(self, t_amb=25.0):
        p = self.p
        extra = p.thermal_kw_cold * max(15.0 - t_amb, 0.0) + p.thermal_kw_hot * max(t_amb - 25.0, 0.0)
        return p.aux_kw + extra

    # ------------------------------------------------------------------------------------------ simulation
    def simulate(self, cycle, soc0=0.9, t_amb=25.0, soc_min=0.05, headwind=0.0, altitude_m=0.0):
        p, m = self.p, self.motor
        pack = self.new_pack(soc0, t_amb)
        dt, v, grade = cycle.dt, cycle.v, cycle.grade
        a = cycle.accel
        n = len(v)
        soc, pb, pw = np.zeros(n), np.zeros(n), np.zeros(n)
        e_trac = e_regen = e_fric = e_aux = 0.0
        limited = 0.0
        aux_kw = self.aux_power_kw(t_amb)
        rho = air_density(t_amb, altitude_m)
        for k in range(n):
            F = self.road_force(v[k], a[k], grade[k], headwind, rho)
            p_wheel = F * v[k]
            pw[k] = p_wheel / 1000.0
            if v[k] < 0.05 and abs(a[k]) < 0.05:
                p_dc = 0.0
            else:
                t_m, w_m = self._motor_point(F, v[k])
                if t_m >= 0:
                    t_cap = m.max_torque(w_m)
                    if t_m > t_cap:                                     # the motor cannot deliver the demanded torque
                        t_m = t_cap
                        limited += dt
                    p_dc = (t_m * w_m + m.loss_w(t_m, w_m)) / 1000.0
                else:                                                   # braking effort: regenerate what the limits allow, brake the rest with friction
                    t_reg = min(-t_m * p.regen_share, m.max_torque(w_m)) if v[k] * 3.6 >= p.regen_min_kmh else 0.0
                    p_mech = t_reg * w_m / 1000.0
                    if p_mech > p.regen_max_kw:
                        t_reg *= p.regen_max_kw / p_mech
                    eta = m.efficiency(-t_reg, w_m) if t_reg > 0 else 0.0
                    p_dc = -(t_reg * w_m * eta) / 1000.0
                    brake_w = -(F * v[k]) / 1000.0                      # braking power at the wheels (kW, positive)
                    e_fric += max(brake_w - t_reg * w_m / (p.gear_eff * 1000.0 if t_reg else 1.0), 0.0) * dt / 3600.0
            p_req = p_dc + aux_kw
            if p_req >= 0:
                got = -pack.charge(-p_req, dt / 3600.0)                  # battery delivers (kW)
                if got < p_req - 1e-6:
                    limited += dt
                e_trac += max(p_dc, 0.0) * dt / 3600.0
                e_aux += aux_kw * dt / 3600.0
                pb[k] = got
            else:
                taken = pack.charge(-p_req, dt / 3600.0)                 # battery accepts (kW, positive charging)
                e_regen += taken * dt / 3600.0 + aux_kw * dt / 3600.0
                e_aux += aux_kw * dt / 3600.0
                pb[k] = -taken
            soc[k] = pack.soc
        net = float(np.sum(pb) * dt / 3600.0)
        return TripResult(cycle.t, v, soc, pb, pw, cycle.distance_km, net, e_regen, e_fric, e_trac, e_aux, limited, p.battery_kwh, soc_min, pack.temp)

    # ------------------------------------------------------------------------------------------ steady-state figures
    def cruise_consumption(self, speed_kmh, grade_percent=0.0, t_amb=25.0):
        """Battery energy per km (Wh/km) at a steady speed (no acceleration), including motor, inverter and auxiliary losses."""
        v = speed_kmh / 3.6
        F = self.road_force(v, 0.0, math.atan(grade_percent / 100.0))
        t_m, w_m = self._motor_point(F, v)
        if t_m > self.motor.max_torque(w_m):
            raise ValueError(f"{speed_kmh:g} km/h on a {grade_percent:g} % grade exceeds the motor's capability")
        p_dc = (max(t_m, 0.0) * w_m + self.motor.loss_w(t_m, w_m)) / 1000.0 if t_m >= 0 else -self.motor.efficiency(t_m, w_m) * abs(t_m) * w_m / 1000.0
        return 1000.0 * (p_dc + self.aux_power_kw(t_amb)) / speed_kmh

    def max_speed_kmh(self, grade_percent=0.0):
        lo, hi = 0.0, 300.0
        th = math.atan(grade_percent / 100.0)
        for _ in range(50):
            mid = 0.5 * (lo + hi)
            v = mid / 3.6
            t_m, w_m = self._motor_point(self.road_force(v, 0.0, th), v)
            if t_m <= self.motor.max_torque(w_m) and w_m <= self.motor.w_grid[-1]:
                lo = mid
            else:
                hi = mid
        return lo

    def acceleration_time(self, v0_kmh, v1_kmh, dt=0.02):
        """Time (s) to accelerate on a flat road at full motor torque, limited by the motor envelope, the battery's power limit and tyre grip."""
        p = self.p
        pack = self.new_pack(0.9)
        v, t = v0_kmh / 3.6, 0.0
        grip = p.mu_tyre * p.drive_wheel_load * p.mass_kg * G
        while v < v1_kmh / 3.6 and t < 120.0:
            w_m = v / p.wheel_radius * p.gear_ratio
            t_m = self.motor.max_torque(w_m)
            p_cap = (pack.max_discharge_power() - self.aux_power_kw()) * 1000.0
            p_motor = t_m * w_m + self.motor.loss_w(t_m, w_m)
            if p_motor > p_cap > 0:
                t_m *= p_cap / p_motor
            F = min(t_m * p.gear_ratio * p.gear_eff / p.wheel_radius, grip)
            a = (F - self.road_force(v, 0.0, 0.0)) / (p.mass_kg * p.rotating_mass_factor)
            if a <= 0.01:
                return math.inf
            v += a * dt
            t += dt
        return t

    def gradeability(self, speed_kmh=30.0):
        """Steepest grade (%) the vehicle can climb at the given speed."""
        v = speed_kmh / 3.6
        lo, hi = 0.0, 60.0
        for _ in range(50):
            mid = 0.5 * (lo + hi)
            t_m, w_m = self._motor_point(self.road_force(v, 0.0, math.atan(mid / 100.0)), v)
            if t_m <= self.motor.max_torque(w_m):
                lo = mid
            else:
                hi = mid
        return lo

    def range_at_speed(self, speed_kmh, soc0=0.9, soc_min=0.05, grade_percent=0.0, t_amb=25.0):
        usable = (soc0 - soc_min) * self.p.battery_kwh * 1000.0
        return usable / self.cruise_consumption(speed_kmh, grade_percent, t_amb)
