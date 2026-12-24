"""Drive cycles: speed against time (and optional road grade) for energy-consumption and range studies.

    c = drivecycle.constant(100.0, 600)                    # 100 km/h for 600 s
    c = drivecycle.urban()                                  # synthetic stop-and-go (not a regulatory cycle)
    c = drivecycle.from_csv("wltp_class3.csv")             # your own regulatory cycle: columns time_s, speed_kmh[, grade_percent]
    c.distance_km, c.mean_speed_kmh, c.idle_fraction, c.max_accel, c.positive_kinetic_energy_per_km()

Regulatory cycles (WLTP, UDDS / FTP-75, NEDC, CADC, Artemis) are published as long tables under their own terms and are **not** bundled: load them with
:func:`from_csv`.  The built-in cycles are synthetic and parametric, built from accelerate / cruise / brake / stop legs, and are meant for sensitivity studies
(``urban``, ``highway``, ``mixed``) and for exercising the models, not for homologation figures.
"""
import csv
from dataclasses import dataclass

import numpy as np


@dataclass
class DriveCycle:
    name: str
    t: np.ndarray                 # s, uniform at ``dt``
    v: np.ndarray                 # m/s
    grade: np.ndarray             # road slope, rad (positive uphill)
    dt: float = 1.0

    @property
    def accel(self):
        return np.gradient(self.v, self.dt)

    @property
    def distance_km(self):
        return float(np.sum(self.v) * self.dt / 1000.0)

    @property
    def duration_s(self):
        return float(self.t[-1] - self.t[0] + self.dt)

    @property
    def mean_speed_kmh(self):
        return 3.6 * float(np.mean(self.v))

    @property
    def max_speed_kmh(self):
        return 3.6 * float(self.v.max())

    @property
    def idle_fraction(self):
        return float(np.mean(self.v < 0.1))

    @property
    def max_accel(self):
        return float(self.accel.max())

    @property
    def max_decel(self):
        return float(-self.accel.min())

    def positive_kinetic_energy_per_km(self):
        """Relative positive acceleration energy (m/s^2 sense) per km: sum of positive 0.5 dv^2 over distance, a measure of how dynamic the cycle is (J/kg/km)."""
        dv2 = np.diff(self.v ** 2) * 0.5
        return float(dv2[dv2 > 0].sum() / max(self.distance_km, 1e-9))

    def scaled(self, factor):
        """Same cycle at ``factor`` times the speed (time compressed so the shape is kept): for what-if studies of driving style."""
        return DriveCycle(f"{self.name} x{factor:g}", self.t, self.v * factor, self.grade, self.dt)

    def with_grade(self, percent):
        return DriveCycle(self.name, self.t, self.v, np.full_like(self.v, np.arctan(percent / 100.0)), self.dt)


def _from_legs(name, legs, dt=1.0):
    """legs: list of (duration_s, v_end_kmh): speed ramps linearly to v_end over the duration (use equal speeds for cruise, 0 for stops)."""
    v = [0.0]
    for dur, vend in legs:
        n = max(int(round(dur / dt)), 1)
        v0 = v[-1]
        v += list(np.linspace(v0, vend / 3.6, n + 1)[1:])
    v = np.array(v)
    return DriveCycle(name, np.arange(len(v)) * dt, v, np.zeros_like(v), dt)


def constant(speed_kmh, duration_s, ramp_s=15.0, grade_percent=0.0, dt=1.0):
    c = _from_legs(f"constant {speed_kmh:g} km/h", [(ramp_s, speed_kmh), (duration_s, speed_kmh)], dt)
    c.grade[:] = np.arctan(grade_percent / 100.0)
    return c


def urban(repeats=6):
    """Synthetic city driving: accelerate to 30-50 km/h, cruise, brake, wait; mean speed about 20 km/h, many stops."""
    leg = [(12, 40), (15, 40), (9, 0), (15, 0), (14, 50), (20, 50), (11, 0), (12, 0), (10, 30), (10, 30), (7, 0), (18, 0)]
    return _from_legs("urban (synthetic)", leg * repeats)


def highway(minutes=20):
    legs = [(25, 100), (int(minutes * 60 * 0.4), 100), (20, 120), (int(minutes * 60 * 0.4), 120), (15, 90), (int(minutes * 60 * 0.15), 90), (15, 0)]
    return _from_legs("highway (synthetic)", legs)


def mixed():
    u, h = urban(3), highway(8)
    v = np.concatenate([u.v, h.v])
    return DriveCycle("mixed (synthetic)", np.arange(len(v)) * 1.0, v, np.zeros_like(v), 1.0)


def from_csv(path, name=None, dt=1.0):
    """Read ``time_s, speed_kmh[, grade_percent]`` (header optional) and resample to a uniform step ``dt`` by linear interpolation."""
    rows = []
    with open(path, newline="") as f:
        for r in csv.reader(f):
            try:
                rows.append([float(x) for x in r[:3]])
            except ValueError:
                continue                                  # header or comment
    if len(rows) < 3:
        raise ValueError("a drive cycle needs at least three numeric rows: time_s, speed_kmh[, grade_percent]")
    a = np.array([r + [0.0] * (3 - len(r)) for r in rows])
    if np.any(np.diff(a[:, 0]) <= 0):
        raise ValueError("time must be strictly increasing")
    if np.any(a[:, 1] < 0):
        raise ValueError("speed must not be negative")
    t = np.arange(a[0, 0], a[-1, 0] + 1e-9, dt)
    return DriveCycle(name or str(path), t - t[0], np.interp(t, a[:, 0], a[:, 1]) / 3.6, np.arctan(np.interp(t, a[:, 0], a[:, 2]) / 100.0), dt)
