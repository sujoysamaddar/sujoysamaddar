"""Cell-level battery-pack simulation: a series string of cells with capacity and resistance spread, passive balancing and the capacity the weakest cell leaves usable.

    p = PackSim(cells=96, capacity_ah=60.0, cap_sd=0.02, r_sd=0.08, soc_sd=0.01, seed=1)
    out = p.cycle(current_a=-60.0)                  # discharge at 60 A until the first cell hits the voltage floor
    p.usable_fraction()                             # delivered Ah / mean cell capacity
    p.rest_and_balance(hours=6.0, r_bleed=33.0)
    p.spread_mv()

Each cell has its own capacity, series resistance and state of charge (normal spread).  The string current is common, so the weakest cell reaches an end-of-charge or end-of-discharge voltage first and stops
the whole pack: the usable capacity is that of the weakest cell, which is why spread costs range and why balancing matters.  Cell temperature is a common value; each cell's heat uses its own resistance.
Not modelled: cell-to-cell thermal gradients, hysteresis, ageing during the run.
"""
import math

import numpy as np

from ..core.batterymodel import OCV_SOC, OCV_V


class PackSim:
    def __init__(self, cells=96, capacity_ah=60.0, cap_sd=0.02, r_sd=0.08, soc_sd=0.01, soc0=0.5, r0=1.0e-3, seed=1, v_min=3.0, v_max=4.2):
        rng = np.random.default_rng(seed)
        self.n = int(cells)
        self.cap = capacity_ah * (1.0 + cap_sd * rng.standard_normal(self.n)).clip(0.8, 1.2)
        self.r = r0 * (1.0 + r_sd * rng.standard_normal(self.n)).clip(0.6, 1.6)
        self.soc = (soc0 + soc_sd * rng.standard_normal(self.n)).clip(0.01, 0.99)
        self.v_min, self.v_max = v_min, v_max
        self.nominal_ah = capacity_ah
        self.heat_j = 0.0

    def ocv(self):
        return np.interp(self.soc, OCV_SOC, OCV_V)

    def terminal(self, i):
        """Cell terminal voltages for string current ``i`` (A, positive charges)."""
        return self.ocv() + i * self.r

    def spread_mv(self):
        v = self.ocv()
        return 1000.0 * float(v.max() - v.min())

    def pack_voltage(self, i=0.0):
        return float(self.terminal(i).sum())

    def cycle(self, current_a, dt=1.0, max_hours=10.0):
        """Run with a constant string current until any cell reaches its voltage limit (negative current discharges); returns Ah moved and the limiting cell index."""
        i = float(current_a)
        moved = 0.0
        t = 0.0
        while t < max_hours * 3600:
            v = self.terminal(i)
            if i < 0 and v.min() <= self.v_min:
                return {"ah": moved, "cell": int(np.argmin(v)), "hours": t / 3600.0}
            if i > 0 and v.max() >= self.v_max:
                return {"ah": moved, "cell": int(np.argmax(v)), "hours": t / 3600.0}
            self.soc = (self.soc + i * dt / 3600.0 / self.cap).clip(0.0, 1.0)
            self.heat_j += float(np.sum(i * i * self.r)) * dt
            moved += abs(i) * dt / 3600.0
            t += dt
        return {"ah": moved, "cell": -1, "hours": max_hours}

    def usable_fraction(self):
        """Capacity the string can deliver from full to empty at 0.2 C, as a fraction of the mean cell capacity (runs on a copy)."""
        import copy
        c = copy.deepcopy(self)
        c.cycle(0.2 * c.nominal_ah)                           # charge until the first cell is full
        down = c.cycle(-0.2 * c.nominal_ah)
        return down["ah"] / float(np.mean(self.cap))

    def rest_and_balance(self, hours=6.0, r_bleed=33.0, dt=10.0, threshold_v=0.005):
        """Bleed the cells above the lowest by more than ``threshold_v`` through ``r_bleed`` for ``hours``; returns the Ah dissipated."""
        bled = 0.0
        for _ in range(int(hours * 3600 / dt)):
            v = self.ocv()
            hi = v > v.min() + threshold_v
            if not hi.any():
                break
            ib = np.where(hi, v / r_bleed, 0.0)
            self.soc = (self.soc - ib * dt / 3600.0 / self.cap).clip(0.0, 1.0)
            bled += float(ib.sum()) * dt / 3600.0
        return bled
