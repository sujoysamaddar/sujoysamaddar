"""Electric-vehicle catalog and a seeded generator of daily arrivals for the charging-station simulator."""
from dataclasses import dataclass, field

import numpy as np

from .battery import BatteryPack


@dataclass(frozen=True)
class VehicleType:
    name: str
    capacity_kwh: float
    cells: int                 # series cells: 96 = 400 V class, 192 = 800 V class
    max_dc_kw: float           # DC inlet limit
    max_ac_kw: float           # on-board charger limit
    c_rate: float
    obc_eff: float = 0.92      # on-board charger efficiency


CATALOG = {
    "city": VehicleType("city", 40.0, 96, 75.0, 7.4, 1.6),
    "sedan": VehicleType("sedan", 75.0, 96, 150.0, 11.0, 1.8),
    "suv": VehicleType("suv", 100.0, 192, 250.0, 11.0, 2.0),
    "van": VehicleType("van", 80.0, 96, 100.0, 11.0, 1.5),
    "truck": VehicleType("truck", 300.0, 192, 350.0, 22.0, 1.2),
}
DEFAULT_MIX = {"city": 0.30, "sedan": 0.35, "suv": 0.20, "van": 0.10, "truck": 0.05}
# relative arrival intensity by hour of the day (morning and evening peaks)
HOURLY_SHAPE = [0.2, 0.1, 0.1, 0.1, 0.2, 0.5, 1.2, 2.2, 2.6, 2.0, 1.6, 1.7, 2.0, 1.8, 1.6, 1.7, 2.0, 2.8, 2.9, 2.4, 1.6, 1.0, 0.6, 0.3]


SHAPES = {
    "commuter": HOURLY_SHAPE,
    "evening": [0.1] * 6 + [0.2, 0.2, 0.1, 0.1, 0.1, 0.1, 0.2, 0.3, 0.3, 0.3, 0.6, 2.5, 3.5, 3.5, 2.5, 1.5, 0.6, 0.2],
    "uniform": [1.0] * 24,
    "retail": [0.1, 0.05, 0.05, 0.05, 0.05, 0.1, 0.3, 0.8, 1.5, 2.2, 2.8, 3.2, 3.5, 3.2, 3.0, 3.0, 3.2, 3.5, 3.0, 2.2, 1.4, 0.8, 0.4, 0.2],
}


@dataclass
class Vehicle:
    id: int
    vtype: VehicleType
    arrive_min: float
    dwell_min: float
    soc_arrival: float
    soc_target: float
    fast: bool                 # wants a DC fast charger (short stay) rather than an AC post
    patience_min: float
    pack: BatteryPack | None = field(default=None, repr=False)

    def __post_init__(self):
        if self.pack is None:
            self.pack = BatteryPack(self.vtype.capacity_kwh, self.vtype.cells, self.soc_arrival, self.vtype.c_rate)

    def reset(self):
        """Back to the arrival state (a vehicle list can be simulated several times)."""
        self.pack.soc = self.soc_arrival
        self.pack.temp = self.pack.t_amb
        self.pack.heat_kwh = self.pack.throughput_kwh = 0.0

    @property
    def depart_min(self):
        return self.arrive_min + self.dwell_min

    def energy_needed_kwh(self):
        return max(0.0, (self.soc_target - self.pack.soc) * self.pack.capacity_kwh)


def generate_fleet(vehicles_per_day=100, hours=24.0, mix=None, dc_share=0.5, seed=1, shape=None, park_hours=4.0,
                   fast_target=0.80, park_target=0.95):
    """Vehicles arriving over ``hours`` (a non-homogeneous Poisson process shaped by ``shape`` per hour).
    Fast-charging vehicles stay about 35 min and charge to 80 %; parked vehicles stay a few hours and charge
    to 95 %.  ``shape`` is a list of 24 relative hourly intensities or the name of a preset in ``SHAPES``;
    ``park_hours`` is the typical stay of a parked vehicle; ``fast_target`` and ``park_target`` the state of charge each kind
    of vehicle wants when it leaves.  Seeded, so a run is reproducible."""
    rng = np.random.default_rng(seed)
    mix = mix or DEFAULT_MIX
    names = list(mix)
    probs = np.array([mix[n] for n in names], float)
    probs /= probs.sum()
    shape = np.asarray(SHAPES[shape] if isinstance(shape, str) else (shape if shape is not None else HOURLY_SHAPE), float)
    rate = shape / shape.sum() * vehicles_per_day                       # vehicles per hour of the day
    fleet, vid = [], 0
    for h in range(int(np.ceil(hours))):
        n = rng.poisson(rate[h % 24])
        for m in np.sort(rng.uniform(0, 60, n)):
            t = h * 60.0 + m
            if t >= hours * 60.0:
                continue
            vt = CATALOG[names[rng.choice(len(names), p=probs)]]
            fast = bool(rng.random() < dc_share)
            dwell = float(max(10.0, rng.lognormal(np.log(35.0), 0.35))) if fast else \
                float(max(45.0, rng.lognormal(np.log(park_hours * 60.0), 0.35 if park_hours > 8 else 0.5)))
            soc0 = float(np.clip(rng.beta(2.0, 3.5), 0.05, 0.75))
            vid += 1
            fleet.append(Vehicle(vid, vt, t, dwell, soc0, fast_target if fast else park_target, fast, 15.0 if fast else 30.0))
    return fleet


def load_fleet_csv(path):
    """Read arrivals from a CSV with columns: arrive_min, dwell_min, type, soc_arrival, soc_target[, fast]."""
    import csv
    fleet = []
    with open(path, newline="", encoding="utf-8") as fh:
        for k, row in enumerate(csv.DictReader(fh), 1):
            vt = CATALOG[row["type"].strip().lower()]
            fast = str(row.get("fast", "")).strip().lower() in ("1", "true", "yes") if row.get("fast") else \
                float(row["dwell_min"]) < 90.0
            fleet.append(Vehicle(k, vt, float(row["arrive_min"]), float(row["dwell_min"]), float(row["soc_arrival"]),
                                 float(row["soc_target"]), fast, 15.0 if fast else 30.0))
    return sorted(fleet, key=lambda v: v.arrive_min)
