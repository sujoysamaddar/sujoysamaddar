"""Lifetime and reliability estimates from the thermal results.

    from openpe import reliability as rel
    rel.capacitor_life(l0_h=5000, t_rated=105, t_ambient=60, i_ripple=3.0, esr=0.05, rth=8.0)     # hours
    rel.power_cycling_life(delta_tj=60, tj_mean=100, t_on=1.0, i_bond=15, v_class=1200)            # cycles to failure
    rel.mission_damage(device_params, profile)       # Miner's rule over a duty profile
    rel.mtbf([("C1", 12), ("Q1", 30), ...], t_junction=...)  # parts-count, FIT -> hours

These are the standard first-order models used in design reviews, not a substitute for supplier lifetime curves:
  * electrolytic capacitor: L = L0 * 2^((T_rated - T_core)/10) (the "10 degree rule"), T_core = T_ambient + I^2 * ESR * Rth;
  * power-cycling: the Bayerer model  Nf = A dTj^b1 exp(b2/(Tj+273)) t_on^b3 I^b4 V^b5 D^b6  with the published
    coefficients for aluminium-wire-bonded IGBT modules (accurate to a factor 2-3 at best);
  * parts count: lambda_total = sum(lambda_i * pi_T), Arrhenius temperature factor with Ea = 0.7 eV by default.
"""
import math

_K_B = 8.617e-5          # Boltzmann, eV/K

BAYERER = dict(A=9.34e14, b1=-4.416, b2=1285.0, b3=-0.463, b4=-0.716, b5=-0.761, b6=-0.5)


def capacitor_core_temperature(t_ambient, i_ripple, esr, rth):
    """Core temperature (C) of a capacitor: ambient plus I^2 ESR Rth (Rth in K/W)."""
    return t_ambient + i_ripple ** 2 * esr * rth


def capacitor_life(l0_h, t_rated, t_ambient, i_ripple=0.0, esr=0.0, rth=0.0, v_ratio=1.0, v_exponent=3.0):
    """Expected life (hours) of an aluminium electrolytic: halves for every 10 K above rating; running below rated voltage extends it by ``(1/v_ratio)^v_exponent`` (v_ratio = Vop / Vrated, capped at 2x)."""
    tc = capacitor_core_temperature(t_ambient, i_ripple, esr, rth)
    life = l0_h * 2.0 ** ((t_rated - tc) / 10.0)
    if v_ratio < 1.0:
        life *= min(2.0, (1.0 / v_ratio) ** v_exponent)
    return life


def power_cycling_life(delta_tj, tj_mean, t_on, i_bond, v_class=1200.0, d_bond=300.0, coeff=None):
    """Cycles to failure of a wire-bonded power module (Bayerer).  ``t_on`` heating time per cycle (s), ``i_bond`` current per
    bond wire (A), ``v_class`` voltage class (V; entered as V/100), ``d_bond`` wire diameter (um)."""
    c = dict(BAYERER, **(coeff or {}))
    if delta_tj <= 0:
        return math.inf
    return (c["A"] * delta_tj ** c["b1"] * math.exp(c["b2"] / (tj_mean + 273.0)) * t_on ** c["b3"]
            * i_bond ** c["b4"] * (v_class / 100.0) ** c["b5"] * d_bond ** c["b6"])


def mission_damage(params, profile):
    """Miner's linear damage sum for a mission profile.

    ``params`` = keyword dict for :func:`power_cycling_life` that stays fixed (e.g. ``dict(i_bond=15, v_class=1200)``);
    ``profile`` = list of ``(cycles_per_year, delta_tj, tj_mean, t_on)``.  Returns (damage per year, years to failure)."""
    d = 0.0
    for n, dtj, tjm, ton in profile:
        d += n / power_cycling_life(dtj, tjm, ton, **params)
    return d, (math.inf if d == 0 else 1.0 / d)


def arrhenius_factor(t_junction, t_ref=40.0, ea=0.7):
    return math.exp(ea / _K_B * (1.0 / (t_ref + 273.15) - 1.0 / (t_junction + 273.15)))


def mtbf(parts, t_ref=40.0, ea=0.7):
    """Parts-count MTBF.  ``parts`` = list of ``(name, fit)`` or ``(name, fit, t_junction)`` where fit is failures per 1e9 h
    at ``t_ref``.  Returns (MTBF hours, total FIT, per-part FIT list sorted worst first)."""
    rows = []
    for p in parts:
        name, fit = p[0], float(p[1])
        t = p[2] if len(p) > 2 else t_ref
        rows.append((name, fit * arrhenius_factor(t, t_ref, ea)))
    total = sum(r[1] for r in rows)
    return (math.inf if total == 0 else 1e9 / total), total, sorted(rows, key=lambda r: -r[1])
