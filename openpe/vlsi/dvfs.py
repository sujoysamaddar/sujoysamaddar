"""Voltage and frequency scaling: the energy-optimal supply, frequency at a given voltage, and power gating.

    d = Dvfs(tech.get("28nm"), c_eff_f=2e-9, ileak_a=0.05)         # effective switched capacitance per cycle (F), leakage at nominal Vdd (A)
    d.fmax(0.8)                                                      # Hz, alpha-power law relative to the nominal point
    d.power(v=0.8, f=None)                                           # dynamic + leakage (W) at the maximum frequency for that voltage
    d.energy_per_cycle(v)                                            # J per cycle at fmax(v): has a minimum near the threshold
    d.min_energy_point()                                             # (V, energy, f)
    d.operating_points(f_target)                                     # lowest Vdd that meets a frequency target
    gating_breakeven_us(leakage_w=0.02, wake_energy_uj=5.0)          # idle time above which switching the block off saves energy

``f_max(V) ~ (V - Vth)^alpha / V`` normalised to the nominal point (``f_nom``), dynamic power ``C V^2 f``, leakage ``I_leak (V/Vnom) exp((V - Vnom) / (n Vt) * dibl)`` (DIBL-like voltage dependence),
so energy per operation first falls with ``V^2`` and then rises again as the clock slows and leakage integrates over a longer cycle (the sub-threshold energy minimum).  Frequency below about Vth + 50 mV is
treated as sub-threshold with an exponential law.  Illustrative generic numbers.
"""
import math
from dataclasses import dataclass


@dataclass
class Dvfs:
    tech: object
    c_eff_f: float = 1e-9
    ileak_a: float = 0.02
    f_nom_hz: float | None = None
    n_slope: float = 1.4
    dibl: float = 0.15

    def __post_init__(self):
        if self.f_nom_hz is None:
            self.f_nom_hz = 1.0 / (20.0 * self.tech.fo4_ps * 1e-12)           # a 20-FO4 cycle at nominal voltage

    def fmax(self, v):
        t = self.tech
        vt = 0.02585
        vth = t.vth
        f_nom = self.f_nom_hz
        ref = (t.vdd - vth) ** t.alpha / t.vdd
        if v >= vth + 0.05:
            f = f_nom * ((v - vth) ** t.alpha / v) / ref
            return f
        edge = vth + 0.05                                                     # exponential continuation below the edge
        f_edge = f_nom * ((edge - vth) ** t.alpha / edge) / ref
        return f_edge * math.exp((v - edge) / (self.n_slope * vt))

    def leakage_a(self, v):
        vt = 0.02585
        return self.ileak_a * (v / self.tech.vdd) * math.exp((v - self.tech.vdd) * self.dibl / (self.n_slope * vt))

    def power(self, v, f=None):
        f = self.fmax(v) if f is None else f
        if f > self.fmax(v) * (1 + 1e-9):
            raise ValueError("frequency above what this voltage supports")
        return self.c_eff_f * v * v * f + self.leakage_a(v) * v

    def energy_per_cycle(self, v):
        f = self.fmax(v)
        return self.power(v, f) / f

    def min_energy_point(self, v_lo=0.1, steps=400):
        vs = [v_lo + i * (self.tech.vdd * 1.1 - v_lo) / steps for i in range(steps + 1)]
        v = min(vs, key=self.energy_per_cycle)
        return v, self.energy_per_cycle(v), self.fmax(v)

    def operating_points(self, f_target):
        """Lowest supply (V) whose maximum frequency reaches ``f_target``; raises if even 1.2x nominal is too slow."""
        hi = self.tech.vdd * 1.2
        if self.fmax(hi) < f_target:
            raise ValueError("target frequency not reachable")
        lo = 0.2
        for _ in range(60):
            mid = 0.5 * (lo + hi)
            if self.fmax(mid) >= f_target:
                hi = mid
            else:
                lo = mid
        return hi


def gating_breakeven_us(leakage_w, wake_energy_uj):
    """Idle time (microseconds) above which power-gating a block with the given leakage saves energy overall."""
    return wake_energy_uj / leakage_w if leakage_w > 0 else math.inf
