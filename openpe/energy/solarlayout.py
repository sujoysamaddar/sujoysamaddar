"""Array design: string sizing against the inverter, DC/AC ratio, row pitch, cable sizing and a bill of materials.

    sz = size_strings(module, inverter, t_min=-15, t_max=70)           # allowed modules per string, with the reasoning
    d = design_array(module, inverter, kwp_target=250, dc_ac=1.2, t_min=-15, lat=48)
    print(d.to_text())                                                   # counts, checks, cables, bill of materials
    plant = d.plant(tilt=25, azimuth=180, gcr=d.gcr)                     # an openpe.plant.PVPlant with that array

The voltage limits follow the usual rule: the open-circuit voltage at the lowest expected cell temperature (1000 W/m2) must stay below the
inverter's and the module's maximum system voltage, the maximum-power voltage at the highest cell temperature must stay above the bottom of the MPPT
window, and the string current (Isc x 1.25) must stay below the tracker input rating.  Cables are sized for 1.25 x Isc (DC) with a voltage-drop
limit, copper or aluminium at 70 degC conductor temperature.  Prices in the bill of materials are generic placeholders that you override.
"""
import math
from dataclasses import dataclass, field

from .solar import sun_position

STD_AREAS = [1.5, 2.5, 4, 6, 10, 16, 25, 35, 50, 70, 95, 120, 150, 185, 240, 300, 400, 500, 630]
# ampacity (A) for single-core DC cables clipped to a surface (approximate, 60-70 degC ambient derating included for the larger sizes)
AMPACITY = {1.5: 24, 2.5: 33, 4: 44, 6: 57, 10: 79, 16: 105, 25: 140, 35: 175, 50: 210, 70: 270, 95: 330, 120: 380, 150: 430, 185: 490,
            240: 580, 300: 660, 400: 760, 500: 860, 630: 980}
RHO = {"cu": 0.0172 * (1 + 0.00393 * 45), "al": 0.0282 * (1 + 0.00403 * 45)}      # ohm mm2/m at 70 degC


@dataclass
class StringSizing:
    n_min: int
    n_max: int
    n_best: int
    voc_cold: float
    vmp_hot: float
    vmp_stc: float
    limit: str
    notes: list = field(default_factory=list)

    @property
    def feasible(self):
        return self.n_min <= self.n_max

    def to_text(self):
        out = [f"modules per string: {self.n_min} ... {self.n_max} (best {self.n_best})" if self.feasible else "no string length satisfies both limits",
               f"module Voc at the coldest cell {self.voc_cold:.1f} V, Vmp at the hottest cell {self.vmp_hot:.1f} V, Vmp at STC {self.vmp_stc:.1f} V; "
               f"upper limit set by {self.limit}"]
        out += self.notes
        return "\n".join(out)


def size_strings(module_data, inverter, t_min=-10.0, t_max=70.0):
    """Number of modules per string.  ``t_min`` is the coldest ambient (the cell is at ambient at night/dawn); ``t_max`` the hottest cell temperature."""
    m = module_data.pv_module()
    voc_cold = m.voc_at(1000.0, t_min)
    vmp_hot = m.mpp(1000.0, t_max)[0]
    vmp_stc = module_data.vmp
    vlim = min(inverter.vmax_dc, module_data.vmax_system)
    n_max = int(vlim // voc_cold)
    limit = "the inverter's maximum DC voltage" if inverter.vmax_dc <= module_data.vmax_system else "the module's maximum system voltage"
    n_min = int(math.ceil(max(inverter.vmin_mppt, inverter.vstart or 0.0) / vmp_hot))
    # the MPPT window's upper edge: Vmp at the coldest temperature must still be tracked, but exceeding it only loses energy: report it
    notes = []
    mpp_cold = m.mpp(1000.0, t_min)[0]
    n_window = int(inverter.vmax_mppt // mpp_cold)
    best = min(n_max, max(n_min, int(round(0.5 * (inverter.vmin_mppt + inverter.vmax_mppt) / vmp_stc))))
    best = min(best, n_max)
    if n_window < n_max:
        notes.append(f"above {n_window} modules the coldest-day maximum-power voltage leaves the MPPT window (a small clipping of the voltage, not a safety limit)")
    if best > n_window and n_window >= n_min:
        best = n_window
    return StringSizing(n_min, n_max, best, voc_cold, vmp_hot, vmp_stc, limit, notes)


def row_pitch(slant_m, tilt_deg, lat, azimuth_hours=3.0, day=355):
    """Row pitch (m) so that a row is not shaded when the sun is more than ``azimuth_hours`` from solar noon on the winter solstice (``day`` 355
    in the northern hemisphere, 172 in the southern), and the resulting ground coverage ratio."""
    if lat < 0:
        day = 172
    noon = 12.0
    best = 0.0
    for h in (noon - azimuth_hours, noon + azimuth_hours):
        z, az, _ = sun_position(lat, 0.0, day, h, 0.0)
        elev = 90.0 - float(z)
        if elev <= 1.0:
            return float("inf"), 0.0
        face = 180.0 if lat >= 0 else 0.0
        cosd = math.cos(math.radians(float(az) - face))
        prof = math.atan2(math.tan(math.radians(elev)), max(cosd, 0.05))
        b = math.radians(tilt_deg)
        best = max(best, slant_m * (math.cos(b) + math.sin(b) / math.tan(prof)))
    return best, slant_m / best


def cable_size(current, length_m, voltage, max_drop=0.01, material="cu", phases=1, max_parallel=12, margin=1.25):
    """Smallest standard cross-section (mm2) and number of parallel runs that carry ``margin`` x current with a voltage drop below ``max_drop``
    (fraction of ``voltage``; line-to-line for three phases).  ``length_m`` is the one-way length; ``phases``=1 for a DC or single-phase loop
    (there and back).  Returns (area, drop fraction, runs), or (None, None, None) when nothing fits."""
    rho = RHO[material]
    for runs in range(1, max_parallel + 1):
        ik = current * margin / runs
        for a in STD_AREAS:
            if (material == "al" and a < 16) or AMPACITY[a] < ik:
                continue
            r = rho * length_m / a
            drop = (2.0 * r * current / runs) if phases == 1 else (math.sqrt(3.0) * r * current / runs)
            if drop / voltage <= max_drop:
                return a, drop / voltage, runs
    return None, None, None


def _fmt_cable(a, drop, runs, extra=""):
    if a is None:
        return "no standard size meets the voltage drop"
    return f"{runs} x {a} mm2{extra} ({100 * drop:.2f} % drop)" if runs > 1 else f"{a} mm2{extra} ({100 * drop:.2f} % drop)"


@dataclass
class ArrayDesign:
    module: object
    inverter: object
    n_series: int
    strings_per_inverter: int
    n_inverters: int
    sizing: StringSizing
    kwp: float
    ac_kw: float
    gcr: float
    pitch: float
    tilt: float
    cables: dict
    bom: list
    warnings: list
    land_m2: float | None = None

    @property
    def n_strings(self):
        return self.strings_per_inverter * self.n_inverters

    @property
    def n_modules(self):
        return self.n_series * self.n_strings

    @property
    def dc_ac(self):
        return self.kwp / self.ac_kw

    def plant(self, **kw):
        """An openpe.plant.PVPlant with this array (give tilt, azimuth, tracking, ... as keywords)."""
        from .plant import PVPlant
        kw.setdefault("tilt", self.tilt)
        kw.setdefault("gcr", self.gcr)
        return PVPlant(self.module, self.inverter, n_series=self.n_series, n_strings=self.n_strings, n_inverters=self.n_inverters, **kw)

    def capex(self, per_kwp_extra=0.0):
        return sum(q * p for _, q, _, p in self.bom) + per_kwp_extra * self.kwp

    def to_text(self):
        d = self
        out = [f"{d.n_modules} x {d.module.name} = {d.kwp:,.1f} kWp on {d.n_inverters} x {d.inverter.name} ({d.ac_kw:,.0f} kW AC), DC/AC {d.dc_ac:.2f}",
               f"{d.n_strings} strings of {d.n_series} modules ({d.strings_per_inverter} per inverter, {d.strings_per_inverter / d.inverter.n_mppt:.1f} per tracker input)",
               d.sizing.to_text(),
               f"tilt {d.tilt:g} degrees, row pitch {d.pitch:.2f} m, ground coverage ratio {d.gcr:.2f}" +
               (f", about {d.land_m2:,.0f} m2 of land" if d.land_m2 else "")]
        if d.cables:
            out.append("cables: " + "; ".join(f"{k} {v}" for k, v in d.cables.items()))
        out.append(f"\n{'bill of materials':<40}{'qty':>8}{'unit':>8}{'unit price':>12}{'total':>14}")
        for item, q, u, p in d.bom:
            out.append(f"{item:<40}{q:>8,.0f}{u:>8}{p:>12,.2f}{q * p:>14,.0f}")
        out.append(f"{'total':<68}{d.capex():>14,.0f}")
        for w in d.warnings:
            out.append(f"WARNING: {w}")
        return "\n".join(out)


def design_array(module_data, inverter, kwp_target=None, n_modules=None, dc_ac=1.2, t_min=-10.0, t_max=70.0, lat=48.0, tilt=None,
                 string_len_m=40.0, dc_main_m=60.0, ac_len_m=40.0, combiner_inputs=16, prices=None, orientation="landscape", rows_high=2,
                 material="cu"):
    """Choose string length, strings per inverter and the number of inverters for a target size (kWp), or for a given module count."""
    sz = size_strings(module_data, inverter, t_min, t_max)
    warnings = []
    if not sz.feasible:
        raise ValueError("no string length fits this module and inverter: " + sz.to_text())
    ns = sz.n_best
    p_mod = module_data.pmax / 1000.0
    kwp_string = ns * p_mod
    if n_modules is not None:
        kwp_target = n_modules * p_mod
    if kwp_target is None:
        raise ValueError("give kwp_target or n_modules")
    # inverter count and strings from the DC/AC target, limited by the tracker input current
    i_str = module_data.isc                                                    # the inverter's DC current rating is compared with the array Isc
    per_tracker = max(int(inverter.imax_dc // i_str), 1)                     # strings one tracker can carry
    if inverter.inputs_per_mppt <= 4:                                        # string inverter: limited by its connectors too
        per_tracker = min(per_tracker, inverter.inputs_per_mppt)
    max_strings_inv = inverter.n_mppt * per_tracker
    total_strings = max(1, round(kwp_target / kwp_string))
    best = None
    for n_inv in range(1, max(3, int(2 * kwp_target / (dc_ac * inverter.pac_kw)) + 2)):
        spi = round(total_strings / n_inv)
        if spi < 1 or spi > max_strings_inv:
            continue
        kwp_c, ac_c = spi * n_inv * kwp_string, n_inv * inverter.pac_kw
        cost = abs(kwp_c - kwp_target) / kwp_target + abs(kwp_c / ac_c - dc_ac) / dc_ac
        if best is None or cost < best[0] - 1e-9:
            best = (cost, n_inv, spi)
    if best is None:
        raise ValueError("this inverter cannot carry the strings needed: choose a larger inverter or a shorter string")
    _, n_inv, spi = best
    total_strings = spi * n_inv
    kwp = total_strings * kwp_string
    ac = n_inv * inverter.pac_kw
    # trackers with different numbers of strings: warn when strings do not divide
    if spi % inverter.n_mppt:
        warnings.append(f"{spi} strings per inverter do not divide evenly over {inverter.n_mppt} trackers; unbalanced trackers lose a little energy")
    if kwp / ac > 1.5:
        warnings.append(f"DC/AC ratio {kwp / ac:.2f} is high: expect clipping losses")
    if kwp / ac < 1.0:
        warnings.append(f"DC/AC ratio {kwp / ac:.2f} is below 1: the inverter is oversized")
    # geometry
    tl = abs(lat) * 0.8 if tilt is None else tilt
    length = module_data.length or 2.0
    width = module_data.width or 1.1
    slant = (length * rows_high if orientation == "portrait" else width * rows_high)
    pitch, gcr = row_pitch(slant, tl, lat)
    gcr = min(gcr, 0.9) if gcr else 0.5
    if not math.isfinite(pitch):
        pitch, gcr = slant * 4.0, 0.25
    land = total_strings * ns * (module_data.area or length * width) / max(gcr, 0.05)
    # cables
    v_string = ns * module_data.vmp
    cables = {}
    ca = cable_size(module_data.isc, string_len_m, v_string, 0.01, material)
    cables["DC string"] = _fmt_cable(*ca, extra=f" over {string_len_m:g} m")
    n_comb = math.ceil(total_strings / combiner_inputs)
    i_main = module_data.isc * min(combiner_inputs, total_strings)
    mat_main = "al" if i_main > 100 else material
    cm = cable_size(i_main, dc_main_m, v_string, 0.01, mat_main)
    cables["DC main"] = _fmt_cable(*cm, extra=" Al" if mat_main == "al" else " Cu")
    i_ac = inverter.pac_kw * 1000.0 / (math.sqrt(3.0) * inverter.vac) if inverter.phases == 3 else inverter.pac_kw * 1000.0 / inverter.vac
    mat_ac = "al" if i_ac > 200 else material
    cc = cable_size(i_ac, ac_len_m, inverter.vac, 0.01, mat_ac, phases=3 if inverter.phases == 3 else 1)
    cables["AC (per inverter)"] = _fmt_cable(*cc, extra=" Al" if mat_ac == "al" else " Cu")
    fuse_min = 1.56 * module_data.isc
    std_fuses = [10, 12, 15, 16, 20, 25, 30, 32]
    fuse = next((f for f in std_fuses if f >= fuse_min), None)
    if fuse is None or fuse > module_data.fuse_max:
        cables["string fuse"] = f"needs >= {fuse_min:.1f} A but the module allows {module_data.fuse_max:g} A: check the number of parallel strings"
        if total_strings > 2 and spi > 2:
            warnings.append("string fuse rating conflicts with the module's maximum series fuse")
    else:
        cables["string fuse"] = f"{fuse} A gPV"
    pr = {"module": 0.28, "inverter": 55.0, "structure": 28.0, "dc_cable_string": 1.6, "dc_cable_main": 6.0, "ac_cable": 12.0,
          "combiner": 650.0, "fuse": 4.0, "install": 90.0}
    pr.update(prices or {})
    bom = [
        (module_data.name, n_modules or total_strings * ns, "pcs", module_data.pmax * pr["module"]),
        (inverter.name, n_inv, "pcs", inverter.pac_kw * pr["inverter"] * 1.0),
        ("Mounting structure (per module)", total_strings * ns, "pcs", pr["structure"] * (module_data.area or 2.0) / 2.0),
        ("DC string cable", total_strings * string_len_m * 2, "m", pr["dc_cable_string"]),
        ("DC main cable", n_comb * dc_main_m * 2 * (cm[2] or 1), "m", pr["dc_cable_main"]),
        ("AC cable", n_inv * ac_len_m * (3 if inverter.phases == 3 else 2) * (cc[2] or 1), "m", pr["ac_cable"]),
        ("DC combiner box", n_comb if total_strings > 4 else 0, "pcs", pr["combiner"]),
        ("String fuses (pair)", total_strings, "pcs", pr["fuse"]),
        ("Installation labour (per module)", total_strings * ns, "pcs", pr["install"] / 4.0),
    ]
    bom = [r for r in bom if r[1] > 0]
    return ArrayDesign(module_data, inverter, ns, spi, n_inv, sz, kwp, ac, gcr, pitch, tl, cables, bom, warnings, land)
