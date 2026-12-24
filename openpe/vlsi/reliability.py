"""Transistor ageing: NBTI and HCI threshold-voltage drift and the resulting delay and frequency degradation.

    d = delay_degradation(tech.get("28nm"), years=10, temp_c=105, duty=0.5, vdd_factor=1.0)
    d.dvth_nbti_mv, d.dvth_hci_mv, d.delay_increase_percent, d.fmax_loss_percent
    guardband_percent(tech, years=10, ...)                  # timing margin to reserve at sign-off
    lifetime_years(tech, max_delay_increase_percent=5.0)    # when the delay budget is used up

Power-law models: ``dVth_NBTI = A duty^0.3 (Vdd/Vnom)^gamma exp(-Ea/kT) t^n`` (n = 0.16-0.2, gamma about 4) for PMOS under negative bias, and ``dVth_HCI = B activity (Vdd/Vnom)^m t^0.5`` for the
switching current stress of NMOS.  The delay follows from the alpha-power law, ``delay ~ Vdd / (Vdd - Vth)^alpha``, evaluated with the drifted Vth.  Coefficients are calibrated so that 10 years at 105 C, 50 % duty, nominal
voltage costs about 30-40 mV (28 nm class), the typical order in published data; they are illustrative, not foundry reliability models.  No recovery within the stress profile beyond the duty factor,
no TDDB or SBD (gate-oxide breakdown), no wear-out of SRAM Vmin.
"""
import math
from dataclasses import dataclass

from .powergrid import K_B_EV

YEAR_S = 3.15576e7


@dataclass
class Degradation:
    dvth_nbti_mv: float
    dvth_hci_mv: float
    delay_increase_percent: float

    @property
    def fmax_loss_percent(self):
        return 100.0 * (1.0 - 1.0 / (1.0 + self.delay_increase_percent / 100.0))


def delay_degradation(tech, years=10.0, temp_c=105.0, duty=0.5, activity=0.2, vdd_factor=1.0, n_exp=0.18, gamma=4.0, ea_ev=0.1, a_mv=None, b_mv=None):
    """Threshold drift and delay increase after ``years`` of stress at ``temp_c`` with PMOS stress duty ``duty`` and switching ``activity``; ``vdd_factor`` scales the supply (overvoltage ages faster)."""
    t = max(years, 0.0) * YEAR_S
    ref_t = 10.0 * YEAR_S
    a_mv = 35.0 if a_mv is None else a_mv                        # mV at the 10-year, 50 % duty, 105 C reference
    b_mv = 8.0 if b_mv is None else b_mv                         # mV at 10 years, 20 % activity
    arrh = math.exp(-ea_ev / K_B_EV * (1.0 / (temp_c + 273.15) - 1.0 / 378.15))          # faster when hotter than the 105 C reference
    nbti = a_mv * (duty / 0.5) ** 0.3 * vdd_factor ** gamma * arrh * (t / ref_t) ** n_exp
    hci = b_mv * (activity / 0.2) * vdd_factor ** 6.0 * (t / ref_t) ** 0.5
    vdd = tech.vdd * vdd_factor
    vth0 = tech.vth
    base = vdd / (vdd - vth0) ** tech.alpha
    aged = vdd / (vdd - vth0 - (nbti + hci) * 1e-3) ** tech.alpha
    return Degradation(nbti, hci, 100.0 * (aged / base - 1.0))


def guardband_percent(tech, years=10.0, **kw):
    """Timing margin (percent of the clock period) to reserve for ageing."""
    return delay_degradation(tech, years, **kw).delay_increase_percent


def lifetime_years(tech, max_delay_increase_percent=5.0, max_years=30.0, **kw):
    """Years until the ageing delay increase reaches the budget (``inf`` if it does not within ``max_years``)."""
    if delay_degradation(tech, max_years, **kw).delay_increase_percent < max_delay_increase_percent:
        return math.inf
    lo, hi = 0.0, max_years
    for _ in range(50):
        mid = 0.5 * (lo + hi)
        if delay_degradation(tech, mid, **kw).delay_increase_percent < max_delay_increase_percent:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)
