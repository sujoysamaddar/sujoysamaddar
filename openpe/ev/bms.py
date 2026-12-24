"""Battery-management algorithms: state-of-charge estimation, passive cell balancing and current / voltage / temperature derating.

    cell = CellModel(capacity_ah=50.0, r0=1.0e-3, r1=0.6e-3, c1=20e3)      # Thevenin: OCV(soc) - R0 - (R1 || C1)
    est = EkfSoc(cell, soc0=0.5)                                           # wrong initial guess on purpose
    for i, v in zip(current, voltage): soc = est.update(i, v, dt)
    cc = CoulombCounter(cell.capacity_ah, soc0=0.5)                        # for comparison: open-loop, drifts with sensor offset

    bal = PassiveBalancer(soc_cells, capacity_ah=50.0, r_bleed=33.0)
    bal.step(v_cells, dt_s)                                               # bleeds the highest cells toward the lowest

    limits = BmsLimits(v_min=2.8, v_max=4.2, i_charge_max=100.0, i_discharge_max=200.0)
    limits.charge_limit(soc, v_cell_max, temp)                             # allowed charge current (A) after derating

The cell model is a first-order Thevenin equivalent circuit on the pack's NMC open-circuit-voltage curve (:func:`openpe.core.batterymodel.cell_ocv`); the extended Kalman filter
estimates SOC and the RC voltage from terminal voltage and current, which removes the initial-SOC error and the current-sensor drift that make plain Coulomb counting wander.
Capacity fade, hysteresis, temperature-dependent resistance and cell-to-cell variation inside the estimator are not modelled.
"""
import math
from dataclasses import dataclass

import numpy as np

from ..core.batterymodel import OCV_SOC, OCV_V, cell_ocv


def ocv_slope(soc):
    """d OCV / d SOC (V per unit SOC) from the table (central difference)."""
    h = 0.01
    return (cell_ocv(min(soc + h, 1.0)) - cell_ocv(max(soc - h, 0.0))) / (min(soc + h, 1.0) - max(soc - h, 0.0))


@dataclass
class CellModel:
    capacity_ah: float
    r0: float = 1.0e-3
    r1: float = 0.6e-3
    c1: float = 20e3

    @property
    def tau(self):
        return self.r1 * self.c1

    def step(self, soc, v1, i, dt):
        """Advance the true state with current ``i`` (A, positive = discharge); returns (soc, v1, terminal voltage)."""
        a = math.exp(-dt / self.tau)
        v1n = v1 * a + self.r1 * (1.0 - a) * i
        soc_n = soc - i * dt / (3600.0 * self.capacity_ah)
        return soc_n, v1n, cell_ocv(min(max(soc_n, 0.0), 1.0)) - v1n - self.r0 * i


class CoulombCounter:
    def __init__(self, capacity_ah, soc0=1.0):
        self.cap, self.soc = capacity_ah, soc0

    def update(self, i, v, dt):
        self.soc -= i * dt / (3600.0 * self.cap)
        return self.soc


class EkfSoc:
    """Extended Kalman filter, state ``[soc, v1]``, input current ``i`` (discharge positive), measurement terminal voltage."""

    def __init__(self, cell, soc0=0.5, p0=(0.04, 1e-4), q=(1e-9, 1e-7), r=4e-6):
        self.cell = cell
        self.x = np.array([soc0, 0.0])
        self.P = np.diag(p0)
        self.Q = np.diag(q)
        self.R = r

    @property
    def soc(self):
        return float(self.x[0])

    def update(self, i, v_meas, dt):
        c = self.cell
        a = math.exp(-dt / c.tau)
        F = np.array([[1.0, 0.0], [0.0, a]])
        x_pred = np.array([self.x[0] - i * dt / (3600.0 * c.capacity_ah), self.x[1] * a + c.r1 * (1.0 - a) * i])
        P_pred = F @ self.P @ F.T + self.Q
        soc_c = min(max(x_pred[0], 0.0), 1.0)
        h = cell_ocv(soc_c) - x_pred[1] - c.r0 * i
        H = np.array([[ocv_slope(soc_c), -1.0]])
        S = float((H @ P_pred @ H.T)[0, 0]) + self.R
        K = (P_pred @ H.T / S).ravel()
        self.x = x_pred + K * (v_meas - h)
        self.P = (np.eye(2) - np.outer(K, H)) @ P_pred
        self.x[0] = min(max(self.x[0], -0.05), 1.05)
        return self.soc


class PassiveBalancer:
    """Dissipative balancing: the cells above ``threshold`` of the lowest cell's voltage are bled through ``r_bleed`` until they match."""

    def __init__(self, soc, capacity_ah, r_bleed=33.0, threshold_v=0.005):
        self.soc = np.array(soc, float)
        self.cap, self.r, self.thr = capacity_ah, r_bleed, threshold_v
        self.bled_ah = 0.0

    def voltages(self):
        return np.array([cell_ocv(min(max(s, 0.0), 1.0)) for s in self.soc])

    def step(self, dt_s):
        v = self.voltages()
        bleed = v > v.min() + self.thr
        i = np.where(bleed, v / self.r, 0.0)
        self.soc -= i * dt_s / (3600.0 * self.cap)
        self.bled_ah += float(i.sum()) * dt_s / 3600.0
        return bleed

    def spread_mv(self):
        v = self.voltages()
        return 1000.0 * float(v.max() - v.min())

    def balance(self, target_mv=5.0, dt_s=10.0, max_hours=48.0):
        """Run until the voltage spread is below ``target_mv``; returns hours taken (inf if not reached)."""
        t = 0.0
        while self.spread_mv() > target_mv and t < max_hours * 3600:
            if not self.step(dt_s).any():
                break
            t += dt_s
        return t / 3600.0 if self.spread_mv() <= target_mv else math.inf


@dataclass
class BmsLimits:
    v_min: float = 2.8
    v_max: float = 4.2
    i_charge_max: float = 100.0
    i_discharge_max: float = 200.0
    t_min_charge: float = 0.0
    t_max: float = 55.0

    def charge_limit(self, soc, v_cell_max, temp):
        """Allowed charge current (A): taper near the voltage ceiling, derate when cold (no charging below ``t_min_charge``) or hot."""
        if temp < self.t_min_charge or temp > self.t_max:
            return 0.0
        k = min(max((self.v_max - v_cell_max) / 0.05, 0.0), 1.0)                       # linear taper over the last 50 mV
        cold = 1.0 if temp >= 10.0 else (temp - self.t_min_charge) / (10.0 - self.t_min_charge)
        hot = 1.0 if temp <= 45.0 else (self.t_max - temp) / (self.t_max - 45.0)
        return self.i_charge_max * k * min(cold, hot)

    def discharge_limit(self, soc, v_cell_min, temp):
        if temp > self.t_max:
            return 0.0
        k = min(max((v_cell_min - self.v_min) / 0.2, 0.0), 1.0)
        cold = 1.0 if temp >= 0.0 else max(0.0, 1.0 + temp / 30.0)
        hot = 1.0 if temp <= 45.0 else (self.t_max - temp) / (self.t_max - 45.0)
        return self.i_discharge_max * k * min(cold, hot)

    def fault(self, v_cell_min, v_cell_max, temp, current_a):
        """Names of the protection limits violated (empty list = healthy); positive current discharges."""
        out = []
        if v_cell_max > self.v_max + 0.05:
            out.append("over-voltage")
        if v_cell_min < self.v_min - 0.1:
            out.append("under-voltage")
        if temp > self.t_max + 5:
            out.append("over-temperature")
        if current_a > 1.2 * self.i_discharge_max:
            out.append("discharge over-current")
        if -current_a > 1.2 * self.i_charge_max:
            out.append("charge over-current")
        return out


__all__ = ["CellModel", "CoulombCounter", "EkfSoc", "PassiveBalancer", "BmsLimits", "ocv_slope", "OCV_SOC", "OCV_V"]
