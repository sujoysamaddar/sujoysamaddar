"""On-chip power-grid IR drop on a resistive mesh, and electromigration lifetime.

    g = PowerGrid(tech, die_mm=2.0, nodes=24, sheet_r_mohm_sq=20.0, pad_pitch=6)
    res = g.solve(current_a=5.0)                               # uniform load
    res = g.solve(current_a=5.0, hotspot=(0.5, 0.5, 0.15, 3.0)) # (x, y, radius fraction, weight) concentrates part of the current
    res.worst_drop_mv, res.drop_percent, res.map, res.max_branch_current_a
    mttf_black(j_ma_um2=1.0, temp_c=105, ea_ev=0.9)             # years, Black's equation with a calibration constant

The grid is an ``n x n`` mesh of resistors (the metal layers lumped to one effective sheet resistance, ``R = sheet_r`` per square, one square per mesh branch), supplied through ideal pads at every
``pad_pitch``-th node (flip-chip bumps) and loaded with current sinks.  The nodal equations (a symmetric positive-definite system) are solved directly; ``worst_drop`` is the largest difference
between the pad voltage and any node.  Electromigration: Black's equation ``MTTF = A J^-n exp(Ea / kT)`` with ``n = 2`` and a calibration constant chosen so that 1 mA/um^2 at 105 C and 0.9 eV
lasts 10 years; use measured foundry limits for real design rules.  Not modelled: package inductance (dynamic droop), decap, vias as separate resistances, multiple metal layers.
"""
import math
from dataclasses import dataclass

import numpy as np

K_B_EV = 8.617333e-5


@dataclass
class IRResult:
    voltage: np.ndarray            # node voltages (V), nodes x nodes
    vdd: float
    worst_drop_mv: float
    max_branch_current_a: float

    @property
    def drop_percent(self):
        return 100.0 * self.worst_drop_mv * 1e-3 / self.vdd

    @property
    def map(self):
        return (self.vdd - self.voltage) * 1e3            # mV drop per node


class PowerGrid:
    def __init__(self, tech, die_mm=2.0, nodes=24, sheet_r_mohm_sq=20.0, pad_pitch=6):
        if nodes < 3 or pad_pitch < 1:
            raise ValueError("need at least 3 nodes per side and a pad pitch of 1 or more")
        self.tech, self.n, self.die = tech, int(nodes), die_mm
        self.r_branch = sheet_r_mohm_sq * 1e-3                  # ohm per branch (one square)
        k = max(2, math.ceil(self.n / pad_pitch) + 1)
        pos = sorted({int(round(x)) for x in np.linspace(0, self.n - 1, k)})        # evenly spread, including the die edges
        self.pads = {(i, j) for i in pos for j in pos}

    def _load(self, current_a, hotspot):
        n = self.n
        w = np.ones((n, n))
        if hotspot:
            hx, hy, rad, weight = hotspot
            xs = (np.arange(n) + 0.5) / n
            xx, yy = np.meshgrid(xs, xs, indexing="ij")
            w += weight * (np.hypot(xx - hx, yy - hy) < rad)
        return current_a * w / w.sum()

    def solve(self, current_a, hotspot=None):
        n = self.n
        load = self._load(current_a, hotspot)
        g = 1.0 / self.r_branch
        idx = lambda i, j: i * n + j
        a = np.zeros((n * n, n * n))
        b = np.zeros(n * n)
        for i in range(n):
            for j in range(n):
                k = idx(i, j)
                for di, dj in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                    ii, jj = i + di, j + dj
                    if 0 <= ii < n and 0 <= jj < n:
                        a[k, k] += g
                        a[k, idx(ii, jj)] -= g
                b[k] = -load[i, j]
        for (i, j) in self.pads:                               # ideal supply: fixes the node at Vdd
            k = idx(i, j)
            a[k, :] = 0.0
            a[k, k] = 1.0
            b[k] = self.tech.vdd
        a, b = self._eliminate(a, b)
        v = np.linalg.solve(a, b).reshape(n, n)
        drop = self.tech.vdd - v
        branch = max(float(np.abs(np.diff(v, axis=0)).max()), float(np.abs(np.diff(v, axis=1)).max())) / self.r_branch
        return IRResult(v, self.tech.vdd, float(drop.max() * 1e3), branch)

    def _eliminate(self, a, b):
        """Restore symmetry after pad rows were overwritten: neighbours see the pad as a known voltage."""
        n = self.n
        a2, b2 = a.copy(), b.copy()
        for (i, j) in self.pads:
            k = i * n + j
            for di, dj in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                ii, jj = i + di, j + dj
                if 0 <= ii < n and 0 <= jj < n and (ii, jj) not in self.pads:
                    m = ii * n + jj
                    b2[m] -= a2[m, k] * self.tech.vdd
                    a2[m, k] = 0.0
        return a2, b2


def mttf_black(j_ma_um2, temp_c=105.0, ea_ev=0.9, n_exp=2.0, years_ref=10.0):
    """Electromigration median time to failure in years: ``years_ref`` at 1 mA/um^2 and 105 C, scaled by ``J^-n exp(Ea/k (1/T - 1/Tref))``."""
    if j_ma_um2 <= 0:
        return math.inf
    return years_ref * j_ma_um2 ** -n_exp * math.exp(ea_ev / K_B_EV * (1.0 / (temp_c + 273.15) - 1.0 / 378.15))
