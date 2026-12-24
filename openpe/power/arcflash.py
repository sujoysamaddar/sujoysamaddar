"""Arc-flash incident energy and arc-flash boundary, IEEE 1584-2002 empirical model.

    r = arc_flash(ibf_ka=30, kv=0.48, clearing_time=0.5, equipment="switchgear")
    r.energy_cal_cm2, r.boundary_mm, r.ppe_category

    study = arc_flash_study(ps, bus_specs={"LV": {"equipment": "switchgear", "device": relay, "device_kv": 13.8}})
    print(study_report(study))

Implemented from the published 1584-2002 equations (valid for 208 V - 15 kV, three-phase, 50/60 Hz,
bolted fault 0.7 - 106 kA for systems up to 1 kV and 0.2 - 65 kA above 1 kV).  The 2018 edition's
electrode-configuration model is NOT implemented.  The results are an engineering estimate for
studies and must be verified against the current standard before they are used to label equipment
or select PPE.

Arcing current is evaluated at 100 % and 85 % of the calculated value (as the standard recommends)
and the worse (longer clearing time) case is reported.
"""
import math
from dataclasses import dataclass, field

from .system import PowerSystemError

CAL = 4.184                         # J per calorie
BOUNDARY_ENERGY = 5.0               # J/cm^2 (1.2 cal/cm^2): onset of a second-degree burn

# typical gap (mm) and working distance (mm), IEEE 1584-2002 tables
EQUIPMENT = {
    "switchgear": {"enclosure": "box", "gap": {"lv": 32, "mv5": 104, "mv15": 152}, "wd": {"lv": 610, "mv5": 914, "mv15": 914}},
    "mcc": {"enclosure": "box", "gap": {"lv": 25, "mv5": 104, "mv15": 152}, "wd": {"lv": 455, "mv5": 914, "mv15": 914}},
    "panel": {"enclosure": "box", "gap": {"lv": 25, "mv5": 104, "mv15": 152}, "wd": {"lv": 455, "mv5": 914, "mv15": 914}},
    "cable": {"enclosure": "box", "gap": {"lv": 13, "mv5": 13, "mv15": 13}, "wd": {"lv": 455, "mv5": 455, "mv15": 455}},
    "open": {"enclosure": "open", "gap": {"lv": 40, "mv5": 102, "mv15": 153}, "wd": {"lv": 455, "mv5": 910, "mv15": 910}},
}
# distance exponent x: (open air, switchgear, MCC/panels, cable)
_X = {"lv": {"open": 2.0, "switchgear": 1.473, "mcc": 1.641, "panel": 1.641, "cable": 2.0},
      "mv": {"open": 2.0, "switchgear": 0.973, "mcc": 0.973, "panel": 0.973, "cable": 2.0}}


def _voltage_class(kv):
    return "lv" if kv <= 1.0 else ("mv5" if kv <= 5.0 else "mv15")


def distance_exponent(kv, equipment):
    return _X["lv" if kv <= 1.0 else "mv"][equipment]


def ppe_category(cal_cm2):
    """NFPA 70E arc-rated PPE category from incident energy in cal/cm^2."""
    if cal_cm2 < 1.2:
        return 0
    if cal_cm2 <= 4:
        return 1
    if cal_cm2 <= 8:
        return 2
    if cal_cm2 <= 25:
        return 3
    if cal_cm2 <= 40:
        return 4
    return None                       # above 40 cal/cm^2: no PPE category - de-energise


def arcing_current_ka(ibf_ka, kv, gap_mm, enclosure="box"):
    lg = math.log10(ibf_ka)
    if kv <= 1.0:
        k = -0.153 if enclosure == "open" else -0.097
        v = k + 0.662 * lg + 0.0966 * kv + 0.000526 * gap_mm + 0.5588 * kv * lg - 0.00304 * gap_mm * lg
    else:
        v = 0.00402 + 0.983 * lg
    return 10.0 ** v


@dataclass
class ArcFlashResult:
    bus: str
    kv: float
    equipment: str
    ibf_ka: float
    ia_ka: float
    clearing_time: float
    energy_j_cm2: float
    boundary_mm: float
    working_distance_mm: float
    gap_mm: float
    ia_reduced_ka: float | None = None
    clearing_time_reduced: float | None = None
    warnings: list = field(default_factory=list)

    @property
    def energy_cal_cm2(self):
        return self.energy_j_cm2 / CAL

    @property
    def ppe_category(self):
        return ppe_category(self.energy_cal_cm2)


def arc_flash(ibf_ka, kv, clearing_time, equipment="switchgear", gap_mm=None, working_distance_mm=None,
              grounded=True, bus="", ia_ka=None):
    """Incident energy at the working distance for a given bolted-fault current and clearing time.

    equipment: 'switchgear', 'mcc', 'panel', 'cable' or 'open'.  ``grounded`` = solidly or low-resistance
    grounded system (False for ungrounded / high-resistance grounded).  ``ia_ka`` overrides the computed arcing current.
    """
    if equipment not in EQUIPMENT:
        raise PowerSystemError(f"equipment must be one of {', '.join(EQUIPMENT)}")
    if ibf_ka <= 0 or kv <= 0 or clearing_time <= 0:
        raise PowerSystemError("ibf_ka, kv and clearing_time must be > 0")
    spec = EQUIPMENT[equipment]
    vc = _voltage_class(kv)
    gap = gap_mm or spec["gap"][vc]
    wd = working_distance_mm or spec["wd"][vc]
    enc = spec["enclosure"]
    warn = []
    if not (0.208 <= kv <= 15.0):
        warn.append(f"{kv} kV is outside the 208 V - 15 kV range of the 1584-2002 model")
    lo, hi = (0.7, 106.0) if kv <= 1.0 else (0.2, 65.0)
    if not (lo <= ibf_ka <= hi):
        warn.append(f"bolted fault {ibf_ka:.2f} kA is outside the model range {lo} - {hi} kA")
    ia = ia_ka if ia_ka is not None else arcing_current_ka(ibf_ka, kv, gap, enc)
    k1 = -0.792 if enc == "open" else -0.555
    k2 = -0.113 if grounded else 0.0
    en = 10.0 ** (k1 + k2 + 1.081 * math.log10(ia) + 0.0011 * gap)          # J/cm^2 at 610 mm, 0.2 s
    cf = 1.0 if kv > 1.0 else 1.5
    x = distance_exponent(kv, equipment)
    e = CAL * cf * en * (clearing_time / 0.2) * (610.0 ** x / wd ** x)
    db = (CAL * cf * en * (clearing_time / 0.2) * (610.0 ** x / BOUNDARY_ENERGY)) ** (1.0 / x)
    if e / CAL > 40:
        warn.append("incident energy above 40 cal/cm^2: no PPE category - de-energise before working")
    return ArcFlashResult(bus, kv, equipment, ibf_ka, ia, clearing_time, e, db, wd, gap, warnings=warn)


def arc_flash_study(ps, bus_specs, sc=None, max_time=2.0, v_prefault=1.0):
    """Arc-flash study for the buses in ``bus_specs`` = {bus: {...}} using the short-circuit currents of ``ps``.

    Each spec: equipment=, gap_mm=, working_distance_mm=, grounded=True, and the protective device:
    ``device`` (anything with .time(amps), e.g. an OvercurrentRelay) with ``device_kv`` (the kV at which its
    current is measured, default the bus voltage) - or a fixed ``time`` in seconds.  The clearing time is
    evaluated at 100 % and 85 % of the arcing current and capped at ``max_time``.
    """
    from .shortcircuit import ShortCircuit
    sc = sc or ShortCircuit(ps, v_prefault)
    out = []
    for bus, spec in bus_specs.items():
        f = sc.fault(bus, "3ph")
        kv = ps.buses[bus].kv
        kw = {k: spec[k] for k in ("equipment", "gap_mm", "working_distance_mm", "grounded") if k in spec}
        base = arc_flash(f.i_ka, kv, 1.0, bus=bus, **kw)                         # arcing current at the bus
        ia_full, ia_red = base.ia_ka, 0.85 * base.ia_ka
        dev = spec.get("device")

        def clear(ia):
            if dev is None:
                return float(spec.get("time", 0.5))
            amps = ia * 1000.0 * kv / spec.get("device_kv", kv)
            return min(dev.time(amps), max_time)

        t_full, t_red = clear(ia_full), clear(ia_red)
        r_full = arc_flash(f.i_ka, kv, t_full, bus=bus, ia_ka=ia_full, **kw)
        r_red = arc_flash(f.i_ka, kv, t_red, bus=bus, ia_ka=ia_red, **kw)
        worst = r_red if r_red.energy_j_cm2 > r_full.energy_j_cm2 else r_full
        worst.ia_reduced_ka, worst.clearing_time_reduced = ia_red, t_red
        if t_full >= max_time or t_red >= max_time:
            worst.warnings.append(f"clearing time reached the {max_time:g} s cap (device may not clear the arcing current)")
        out.append(worst)
    return out


def study_report(results):
    rows = [f"{'bus':<10}{'kV':>7}{'equipment':>12}{'Ibf kA':>9}{'Ia kA':>8}{'t (s)':>8}{'E cal/cm2':>11}{'boundary mm':>13}{'PPE':>6}"]
    for r in results:
        cat = r.ppe_category
        rows.append(f"{r.bus:<10}{r.kv:7.3f}{r.equipment:>12}{r.ibf_ka:9.2f}{r.ia_ka:8.2f}{r.clearing_time:8.3f}"
                    f"{r.energy_cal_cm2:11.2f}{r.boundary_mm:13.0f}{('DANGER' if cat is None else cat):>6}")
        for w in r.warnings:
            rows.append(f"    ! {w}")
    rows.append("IEEE 1584-2002 empirical model; verify against the current standard before labelling equipment.")
    return "\n".join(rows)
