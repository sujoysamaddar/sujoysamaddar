"""On-board charger sizing and the charging-interface (EVSE) signalling that limits it.

    d = design_obc(power_kw=11.0, grid="3ph400", v_batt=(250.0, 420.0), f_pfc=70e3, f_dcdc=100e3)
    d.i_grid_rms, d.dc_link_v, d.pfc_inductor_uh, d.dc_link_cap_uf, d.dab, d.efficiency, d.to_text()

    evse_current_limit(duty)        # A, from the pilot-signal PWM duty (IEC 61851 / SAE J1772 relation)
    pilot_state(v_high)             # 'A' (not connected), 'B' (connected), 'C' (charging), 'D' (ventilation), 'F' (fault)

The charger is the usual two stages: an active power-factor-correction front end (single-phase boost PFC, or a three-phase two-level converter) raising the mains to a DC link, then an isolated
DC-DC stage (dual active bridge or LLC) that follows the battery voltage.  The sizing uses textbook equations for current, link voltage, boost inductance and ripple capacitor, and
:func:`openpe.powerelec.converters.design` for the isolated stage; the efficiency figure is a loss-budget estimate (conduction + switching + magnetics lumps), good to about +-1 point.
The EVSE functions implement the published pilot-duty / current relation: duty 10-85 % gives ``I = 0.6 * duty(%)`` amps, 85-96 % gives ``I = 2.5 * (duty(%) - 64)`` amps.
"""
import math
from dataclasses import dataclass, field

from ..powerelec import converters


def evse_current_limit(duty):
    """Maximum continuous current (A) advertised by a pilot signal of duty ``duty`` (0..1); 0 when the duty is outside the permitted ranges (below 10 % or above 96 %)."""
    d = duty * 100.0
    if 10.0 <= d <= 85.0:
        return 0.6 * d
    if 85.0 < d <= 96.0:
        return min(2.5 * (d - 64.0), 80.0)
    return 0.0


def evse_duty_for_current(amps):
    """Pilot duty (0..1) that advertises ``amps``."""
    if not 6.0 <= amps <= 80.0:
        raise ValueError("the pilot signal advertises 6 A to 80 A")
    return amps / 0.6 / 100.0 if amps <= 51.0 else (amps / 2.5 + 64.0) / 100.0


def pilot_state(v_high):
    """Vehicle state from the positive pilot voltage: 12 V A, 9 V B, 6 V C, 3 V D, otherwise fault (thresholds +-1 V)."""
    for name, nominal in (("A", 12.0), ("B", 9.0), ("C", 6.0), ("D", 3.0)):
        if abs(v_high - nominal) <= 1.0:
            return name
    return "F"


@dataclass
class OBCDesign:
    power_kw: float
    grid: str
    i_grid_rms: float
    dc_link_v: float
    pfc_inductor_uh: float
    dc_link_cap_uf: float
    pfc_loss_w: float
    dab: object
    dcdc_loss_w: float
    efficiency: float
    notes: list = field(default_factory=list)

    def to_text(self):
        return (f"{self.power_kw:g} kW on-board charger ({self.grid}): grid current {self.i_grid_rms:.1f} A rms, DC link {self.dc_link_v:.0f} V, PFC inductor {self.pfc_inductor_uh:.0f} uH, "
                f"link capacitor {self.dc_link_cap_uf:.0f} uF, losses PFC {self.pfc_loss_w:.0f} W + DC-DC {self.dcdc_loss_w:.0f} W, efficiency {100 * self.efficiency:.1f} %"
                + "".join("\n  note: " + n for n in self.notes))


GRIDS = {"1ph230": (230.0, 1), "1ph120": (120.0, 1), "3ph400": (400.0, 3), "3ph208": (208.0, 3)}


def design_obc(power_kw, grid="1ph230", v_batt=(250.0, 420.0), f_pfc=70e3, f_dcdc=100e3, ripple_i=0.25, link_ripple=0.05):
    if grid not in GRIDS:
        raise ValueError(f"grid must be one of {', '.join(GRIDS)}")
    vac, phases = GRIDS[grid]
    p = power_kw * 1000.0
    eta_pfc, eta_dc = 0.985, 0.975
    p_in = p / (eta_pfc * eta_dc)
    if phases == 1:
        i_rms = p_in / vac
        v_link = max(400.0, 1.15 * math.sqrt(2) * vac * 1.1)                       # above the peak of the highest mains
        ipk = math.sqrt(2) * i_rms
        l = (math.sqrt(2) * vac) * (1 - math.sqrt(2) * vac / v_link) / (f_pfc * ripple_i * ipk)          # boost inductance at the mains peak
        c = p / (2 * math.pi * 2 * 50.0 * v_link ** 2 * link_ripple * 0.5)            # 100 Hz power pulsation must be buffered
    else:
        i_rms = p_in / (math.sqrt(3) * vac)
        v_link = max(700.0, 1.2 * math.sqrt(2) * vac * 1.1)
        ipk = math.sqrt(2) * i_rms
        l = (v_link / 4.0) / (f_pfc * ripple_i * ipk) * 0.5                          # ripple at the worst point of the line cycle
        c = p / (2 * math.pi * 6 * 50.0 * v_link ** 2 * link_ripple * 0.5) * 3.0
    vb = 0.5 * (v_batt[0] + v_batt[1])
    ib = p / vb
    dab = converters.design("dab", vin=v_link, vout=vb, iout=ib, fsw=f_dcdc)
    r_sw = 0.02 if v_link > 600 else 0.04
    cond = 3.0 * i_rms ** 2 * r_sw * (1.0 if phases == 3 else 0.8) * (2 if phases == 1 else 1)
    sw = p * f_pfc * 2.5e-9 * (v_link / 400.0)
    mag = 0.004 * p
    pfc_loss = cond + sw + mag
    try:
        eta_dab = float(dab.efficiency(ib))
    except Exception:                                                                 # the topology library's estimate is optional
        eta_dab = eta_dc
    dc_loss = p * (1.0 / eta_dab - 1.0)
    eta = p / (p + pfc_loss + dc_loss)
    notes = []
    if v_batt[1] / v_batt[0] > 1.8:
        notes.append("battery voltage range wider than 1.8:1: the dual active bridge loses soft switching at the extremes; consider an LLC with a switched winding")
    if phases == 1 and power_kw > 7.4:
        notes.append("above 7.4 kW a single-phase connection needs more than 32 A: check the supply (common limit)")
    return OBCDesign(power_kw, grid, i_rms, v_link, l * 1e6, c * 1e6, pfc_loss, dab, dc_loss, eta, notes)
