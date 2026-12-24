"""Lithium-ion capacity fade: calendar and cycling ageing, and what it does to range.

    a = AgingModel()                                  # generic NMC parameters
    q = a.capacity_fade(years=8, cycles_per_day=0.7, dod=0.6, temp_c=25, soc_avg=0.55)     # fraction of capacity lost
    a.years_to_eol(cycles_per_day=0.7, dod=0.6, temp_c=30)                                   # years to 80 % remaining capacity
    a.capacity_after(...)  ;  a.range_after(range_new_km, ...)

Semi-empirical model of the form used in the ageing literature: calendar loss ``q_cal = b_cal exp(-Ea_cal / R (1/T - 1/Tref)) f(SOC) sqrt(t)`` and cycling loss
``q_cyc = b_cyc exp(-Ea_cyc / R (1/T - 1/Tref)) g(DoD) (Ah throughput / capacity)^z`` with ``z`` about 0.55, summed (a linear superposition).  The coefficients are generic placeholders
chosen to give about 80 % capacity after 8 years or 1 500 full-equivalent cycles at 25 C, consistent with typical automotive warranties; **fit them to cell test data before using the
numbers for a specific chemistry**.

Also modelled (generic, same caveat): **resistance growth** (``resistance_factor``: internal resistance rises roughly twice as fast as capacity falls, which cuts the available power and efficiency) and
**lithium plating** when charging cold at a high rate (``plating_loss``: extra, irreversible capacity loss per equivalent full cycle charged below 10 C, rising steeply with C-rate and falling temperature).
Fast-charging stress beyond the Arrhenius factor and the knee at the end of life are not modelled.
"""
import math
from dataclasses import dataclass

R_GAS = 8.314
T_REF = 298.15


@dataclass
class AgingModel:
    b_cal: float = 0.025              # fractional capacity loss per sqrt(year) at 25 C and mid SOC
    ea_cal: float = 35e3              # J/mol
    soc_stress: float = 0.6           # extra calendar stress per unit SOC above 0.5 (high SOC ages faster)
    b_cyc: float = 0.0035             # loss per (equivalent full cycles)^z at 25 C and 100 % DoD
    ea_cyc: float = 25e3
    z: float = 0.55
    resistance_per_fade: float = 2.0
    plating_coeff: float = 2.0e-4     # capacity fraction per cold equivalent cycle at 1 C and 0 C (illustrative)
    dod_exp: float = 1.3              # cycling stress grows with depth of discharge to this power per cycle

    def _arrh(self, ea, temp_c):
        return math.exp(-ea / R_GAS * (1.0 / (temp_c + 273.15) - 1.0 / T_REF))

    def calendar_loss(self, years, temp_c=25.0, soc_avg=0.5):
        return self.b_cal * self._arrh(self.ea_cal, temp_c) * (1.0 + self.soc_stress * (soc_avg - 0.5)) * math.sqrt(max(years, 0.0))

    def cycle_loss(self, equivalent_full_cycles, dod=0.6, temp_c=25.0):
        """Loss after ``equivalent_full_cycles`` (Ah throughput / capacity / 2... counted as full-depth equivalents) at depth of discharge ``dod`` per cycle."""
        efc = max(equivalent_full_cycles, 0.0)
        return self.b_cyc * self._arrh(self.ea_cyc, temp_c) * (dod ** (self.dod_exp - 1.0)) * efc ** self.z

    def capacity_fade(self, years, cycles_per_day=1.0, dod=0.6, temp_c=25.0, soc_avg=0.5):
        """Fraction of the original capacity lost (0..1)."""
        efc = cycles_per_day * dod * 365.0 * years
        return min(self.calendar_loss(years, temp_c, soc_avg) + self.cycle_loss(efc, dod, temp_c), 1.0)

    def capacity_after(self, capacity_kwh, **kw):
        return capacity_kwh * (1.0 - self.capacity_fade(**kw))

    def years_to_eol(self, eol=0.2, max_years=40.0, **kw):
        """Years until the capacity loss reaches ``eol`` (default 20 %, i.e. 80 % remaining)."""
        kw = {k: v for k, v in kw.items() if k != "years"}
        lo, hi = 0.0, max_years
        if self.capacity_fade(years=hi, **kw) < eol:
            return math.inf
        for _ in range(60):
            mid = 0.5 * (lo + hi)
            if self.capacity_fade(years=mid, **kw) < eol:
                lo = mid
            else:
                hi = mid
        return 0.5 * (lo + hi)

    def range_after(self, range_new_km, **kw):
        """Range of an aged pack: proportional to the remaining capacity (consumption per km unchanged)."""
        return range_new_km * (1.0 - self.capacity_fade(**kw))

    def resistance_factor(self, **kw):
        """Internal resistance relative to new (>= 1): grows by ``resistance_per_fade`` times the capacity fade (default 2.0)."""
        return 1.0 + self.resistance_per_fade * self.capacity_fade(**kw)

    def plating_loss(self, cold_cycles, c_rate=1.0, temp_c=0.0):
        """Capacity fraction lost to lithium plating after ``cold_cycles`` equivalent full cycles charged at ``c_rate`` and ``temp_c`` (zero above 10 C and at or below 0.2 C)."""
        if temp_c >= 10.0 or c_rate <= 0.2:
            return 0.0
        return self.plating_coeff * max(cold_cycles, 0.0) * (c_rate - 0.2) ** 1.5 * (10.0 - temp_c) / 10.0

    def power_fade(self, **kw):
        """Fraction of the original peak power still available (matched-load estimate, ``1 / resistance_factor``)."""
        return 1.0 / self.resistance_factor(**kw)
