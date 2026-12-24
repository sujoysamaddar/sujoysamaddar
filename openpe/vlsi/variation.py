"""Process-voltage-temperature corners and statistical variation.

    corners = variation.corner_delays(tech.get("65nm"))              # TT / FF / SS / FS / SF FO4 (alpha-power model) with +-10 % Vdd and temperature
    mc = variation.path_delay_monte_carlo(tech.get("65nm"), stages=12, a_vt=2.5, n=20000, seed=1)     # distribution of a logic path
    mc.mean_ps, mc.sigma_ps, mc.p99_ps, mc.yield_at(target_ps)

Delay model (Sakurai-Newton): ``t = k C Vdd / (Pc (Vdd - Vth)^alpha)`` with the threshold and mobility shifted by corner and by temperature (-1 mV/K threshold, mobility
~ T^-1.5).  Random variation uses Pelgrom's law ``sigma_Vth = A_vt / sqrt(W L)`` with ``a_vt`` in mV um: independent per transistor, so a path of N identical stages
has ``sigma/mu`` falling like ``1/sqrt(N)`` (plus a die-to-die systematic term ``sigma_global`` that does not average).
"""
import math
from dataclasses import dataclass

import numpy as np

CORNERS = {                       # (nmos vth shift V, pmos vth shift V, drive factor n, drive factor p)
    "TT": (0.0, 0.0, 1.0, 1.0), "FF": (-0.04, -0.04, 1.08, 1.08), "SS": (0.04, 0.04, 0.92, 0.92),
    "FS": (-0.04, 0.04, 1.08, 0.92), "SF": (0.04, -0.04, 0.92, 1.08),
}


def _drive(tech, vdd, vth, scale, temp_c):
    t = (temp_c + 273.15) / 300.0
    vt = vth - 1e-3 * (temp_c - 27.0)
    mob = t ** -1.5
    ov = max(vdd - vt, 1e-3)
    return scale * mob * (tech.idsat_n * 1e-6) * (ov / (tech.vdd - tech.vth)) ** tech.alpha


def fo4_ps(tech, corner="TT", vdd_scale=1.0, temp_c=27.0, dvth=0.0):
    """FO4 delay (ps) at a corner, scaled from the technology's nominal FO4 by the drive-current ratio (and the supply: delay ~ Vdd / Idsat)."""
    dn, dp, kn, kp = CORNERS[corner]
    vdd = tech.vdd * vdd_scale
    i_n = _drive(tech, vdd, tech.vth + dn + dvth, kn, temp_c)
    i_p = _drive(tech, vdd, tech.vth + dp + dvth, kp, temp_c)
    i_nom = tech.idsat_n * 1e-6
    ratio = (vdd / tech.vdd) * (i_nom / (0.5 * (i_n + i_p)))
    return tech.fo4_ps * ratio


def edge_delays(tech, corner="TT", vdd_scale=1.0, temp_c=27.0):
    """(falling, rising) output delay (ps) of a balanced inverter at a corner: the NMOS sets the falling edge, the PMOS the rising one, so skewed corners (FS, SF)
    move the two edges in opposite directions."""
    dn, dp, kn, kp = CORNERS[corner]
    vdd = tech.vdd * vdd_scale
    i_n = _drive(tech, vdd, tech.vth + dn, kn, temp_c)
    i_p = _drive(tech, vdd, tech.vth + dp, kp, temp_c) * (tech.idsat_p / tech.idsat_n)
    nom_n = tech.idsat_n * 1e-6
    nom_p = tech.idsat_n * 1e-6 * (tech.idsat_p / tech.idsat_n)
    return tech.fo4_ps * (vdd / tech.vdd) * nom_n / i_n, tech.fo4_ps * (vdd / tech.vdd) * nom_p / i_p


def corner_delays(tech):
    """FO4 delay (ps) at the five process corners x {Vdd -10 %, nominal, +10 %} x {-40, 27, 125 C} (the extremes that matter for sign-off)."""
    out = {}
    for c in CORNERS:
        for v in (0.9, 1.0, 1.1):
            for t in (-40.0, 27.0, 125.0):
                out[(c, v, t)] = fo4_ps(tech, c, v, t)
    return out


@dataclass
class MonteCarlo:
    samples_ps: np.ndarray
    nominal_ps: float

    @property
    def mean_ps(self):
        return float(self.samples_ps.mean())

    @property
    def sigma_ps(self):
        return float(self.samples_ps.std(ddof=1))

    @property
    def p99_ps(self):
        return float(np.percentile(self.samples_ps, 99))

    def yield_at(self, target_ps):
        return float(np.mean(self.samples_ps <= target_ps))

    def __repr__(self):
        return (f"path delay: nominal {self.nominal_ps:.2f} ps, mean {self.mean_ps:.2f}, sigma {self.sigma_ps:.3f} "
                f"({100 * self.sigma_ps / self.mean_ps:.1f} %), 99th percentile {self.p99_ps:.2f}")


def path_delay_monte_carlo(tech, stages=12, a_vt=2.5, sigma_global=0.0, n=10000, seed=0, width_um=None):
    """Distribution of the delay of a ``stages``-deep FO4 chain under random threshold variation (Pelgrom ``a_vt`` in mV um) and an optional global shift (V sigma)."""
    rng = np.random.default_rng(seed)
    w = width_um or tech.w_unit
    sig = a_vt * 1e-3 / math.sqrt(w * tech.lmin_um)
    nominal = stages * tech.fo4_ps
    dv = rng.normal(0.0, sig, (n, stages)) + rng.normal(0.0, sigma_global, (n, 1))
    ov0 = tech.vdd - tech.vth
    # delay ~ 1 / (Vdd - Vth)^alpha, normalised to the nominal stage
    d = tech.fo4_ps * (ov0 / np.maximum(tech.vdd - tech.vth - dv, 1e-3)) ** tech.alpha
    return MonteCarlo(d.sum(axis=1), nominal)


def sigma_vth(tech, a_vt=2.5, width_um=None):
    """Pelgrom threshold mismatch (V) of one transistor."""
    return a_vt * 1e-3 / math.sqrt((width_um or tech.w_unit) * tech.lmin_um)
