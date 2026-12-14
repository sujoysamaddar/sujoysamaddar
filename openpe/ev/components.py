"""Catalog of standard components for the charging station's power distribution module.

The values are typical class values (distribution transformers to EU tier-2 style losses, XLPE copper cables,
MCCB frames, busbars, EV chargers) - replace them with datasheet values for a real design.  Selection helpers
pick the smallest standard size that satisfies a duty.
"""
import math
from dataclasses import dataclass, field

from ..power.economics import CableType

SQRT3 = math.sqrt(3.0)


# ------------------------------------------------------------------------------------ transformers
@dataclass(frozen=True)
class TransformerSpec:
    kva: float
    z_pct: float
    no_load_w: float
    load_loss_w: float          # copper loss at rated load
    xr: float = 6.0

    def losses_w(self, s_kva):
        x = s_kva / self.kva
        return self.no_load_w + self.load_loss_w * x * x


TRANSFORMERS = {k: TransformerSpec(k, z, a0, ak, xr) for k, z, a0, ak, xr in [
    (100, 4.0, 145, 1750, 3.0), (160, 4.0, 210, 2350, 3.5), (250, 4.0, 300, 3250, 4.0), (315, 4.0, 360, 3900, 4.5),
    (400, 4.0, 430, 4600, 5.0), (500, 4.0, 510, 5500, 5.5), (630, 4.0, 600, 6500, 6.0), (800, 6.0, 650, 8400, 7.0),
    (1000, 6.0, 770, 10500, 8.0), (1250, 6.0, 950, 13500, 9.0), (1600, 6.0, 1200, 17000, 10.0),
    (2000, 6.0, 1450, 21000, 11.0), (2500, 6.0, 1750, 26500, 12.0)]}


def select_transformer(s_kva, loading_limit=1.0):
    """Smallest standard transformer whose rating covers ``s_kva`` at the permitted loading."""
    for k in sorted(TRANSFORMERS):
        if k * loading_limit >= s_kva:
            return TRANSFORMERS[k]
    raise ValueError(f"no standard transformer covers {s_kva:.0f} kVA (largest is {max(TRANSFORMERS)} kVA)")


# ------------------------------------------------------------------------------------ cables
def _cable(area, amp, r, x):
    return CableType(f"Cu XLPE {area} mm2", float(area), float(amp), r_ohm_km=float(r), x_ohm_km=float(x))


CABLES = [_cable(*c) for c in [
    (16, 100, 1.47, 0.082), (25, 130, 0.93, 0.080), (35, 160, 0.67, 0.079), (50, 190, 0.49, 0.078),
    (70, 240, 0.34, 0.077), (95, 290, 0.25, 0.076), (120, 335, 0.20, 0.076), (150, 380, 0.16, 0.075),
    (185, 430, 0.13, 0.075), (240, 500, 0.098, 0.074), (300, 570, 0.079, 0.074)]]


def cable_by_area(area_mm2):
    for c in CABLES:
        if c.area_mm2 == area_mm2:
            return c
    raise ValueError(f"no catalog cable of {area_mm2} mm2; choose from {[int(c.area_mm2) for c in CABLES]}")


def select_feeder(i_a, length_km, v_ll, isc_ka=10.0, clearing_s=0.2, max_drop_pct=3.0, derating=0.85, pf=0.95):
    """Smallest catalog cable (up to 4 parallel runs) meeting ampacity (derated), voltage drop and short-circuit
    withstand.  Returns (cable, runs)."""
    from ..power.economics import check_cable
    for runs in (1, 2, 3, 4):
        for c in CABLES:
            chk = check_cable(c, i_a / runs, length_km, v_ll, isc_ka / runs, clearing_s, pf=pf,
                              max_drop_pct=max_drop_pct, derating=derating)
            if chk.ok:
                return c, runs
    raise ValueError(f"no catalog feeder carries {i_a:.0f} A over {length_km * 1000:.0f} m")


# ------------------------------------------------------------------------------------ breakers and busbars
@dataclass(frozen=True)
class BreakerSpec:
    frame_a: float
    icu_ka: float
    kind: str = "MCCB"


BREAKERS = [BreakerSpec(a, k, "MCB" if a <= 63 else "MCCB" if a <= 1600 else "ACB") for a, k in [
    (32, 10), (63, 10), (100, 36), (160, 36), (250, 36), (400, 50), (630, 50), (800, 65), (1000, 65), (1250, 65),
    (1600, 65), (2000, 80), (2500, 80), (3200, 80)]]


def select_breaker(i_load, isc_ka=0.0, margin=1.25):
    """Smallest frame >= margin * load whose breaking capacity covers the prospective fault current."""
    for b in BREAKERS:
        if b.frame_a >= margin * i_load and b.icu_ka >= isc_ka:
            return b
    raise ValueError(f"no catalog breaker for {i_load:.0f} A / {isc_ka:.0f} kA")


BUSBARS = [(630, "Cu 40x5"), (800, "Cu 50x5"), (1000, "Cu 60x5"), (1250, "Cu 80x5"), (1600, "Cu 100x10"),
           (2000, "Cu 2x80x5"), (2500, "Cu 2x100x10"), (3200, "Cu 3x100x10")]


def select_busbar(i_load):
    for a, name in BUSBARS:
        if a >= i_load:
            return a, name
    raise ValueError(f"no catalog busbar for {i_load:.0f} A")


# ------------------------------------------------------------------------------------ chargers
# harmonic spectrum of the charger's line current: {order: % of fundamental}
SPECTRUM_AFE = {5: 2.5, 7: 1.8, 11: 1.0, 13: 0.8}            # active front end (low THD)
SPECTRUM_DIODE = {5: 28.0, 7: 14.0, 11: 7.0, 13: 5.0}        # passive diode bridge with PFC-less front end
SPECTRUM_OBC = {3: 6.0, 5: 4.0, 7: 2.5, 9: 1.5}              # single-phase on-board charger


@dataclass(frozen=True)
class ChargerType:
    name: str
    kind: str                   # "ac" or "dc"
    rated_kw: float             # output power (AC: delivered to the vehicle; DC: into the battery)
    eff_peak: float
    standby_w: float
    pf: float
    phases: int = 3
    spectrum: dict = field(default_factory=dict, hash=False, compare=False)
    cost_eur: float = 0.0

    def efficiency(self, out_kw):
        """Wall-to-outlet efficiency at an output power: ``eff_peak`` at rated output, lower at light load where the
        fixed losses dominate (about 90 % at 10 % load for a DC charger)."""
        x = max(1e-3, min(1.0, out_kw / self.rated_kw))
        return max(0.5, self.eff_peak - 0.06 * (1.0 - x) ** 2 - 0.002 * (1.0 / x - 1.0))

    def grid_kw(self, out_kw):
        """Power drawn from the AC supply for an output ``out_kw`` (includes standby when idle)."""
        if out_kw <= 1e-6:
            return self.standby_w / 1000.0
        return out_kw / self.efficiency(out_kw) + self.standby_w / 1000.0

    def current_a(self, grid_kw, v_ll=400.0):
        return grid_kw * 1000.0 / (SQRT3 * v_ll * self.pf) if self.phases == 3 else grid_kw * 1000.0 / (v_ll / SQRT3 * self.pf)


CHARGERS = {c.name: c for c in [
    ChargerType("AC7", "ac", 7.4, 0.95, 8, 0.98, 1, SPECTRUM_OBC, 900),
    ChargerType("AC11", "ac", 11.0, 0.95, 10, 0.98, 3, SPECTRUM_OBC, 1300),
    ChargerType("AC22", "ac", 22.0, 0.95, 12, 0.98, 3, SPECTRUM_OBC, 1800),
    ChargerType("DC50", "dc", 50.0, 0.955, 60, 0.99, 3, SPECTRUM_AFE, 18000),
    ChargerType("DC150", "dc", 150.0, 0.965, 90, 0.99, 3, SPECTRUM_AFE, 55000),
    ChargerType("DC350", "dc", 350.0, 0.97, 120, 0.99, 3, SPECTRUM_AFE, 130000),
    ChargerType("DC60OLD", "dc", 60.0, 0.93, 80, 0.93, 3, SPECTRUM_DIODE, 12000)]}
