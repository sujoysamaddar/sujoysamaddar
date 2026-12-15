"""Solar resource and photovoltaic system energy yield.

    sys = PVSystem(kwp=10, lat=48.1, lon=11.6, tz=1, tilt=35, azimuth=180)
    day = sys.day(172, dt_min=10, sky=0.8)        # one day: irradiance, cell temperature, DC and AC power
    yr  = sys.year(climate="temperate")           # a year: monthly energy, specific yield, performance ratio
    best = optimize_tilt(sys)                     # annual energy against tilt (and azimuth)

The chain, each step a standard model
  sun position          NOAA equations (declination, equation of time, hour angle): zenith and azimuth from latitude, longitude, day, time
  clear-sky irradiance  Haurwitz global horizontal; Erbs correlation splits it into direct and diffuse
  clouds                a seeded clearness-index series (AR(1)); ``sky`` is the day's mean clearness relative to clear sky
  plane of array        Hay-Davies sky diffuse + beam + ground-reflected, for a fixed tilt and azimuth or a single-axis N-S tracker
  cell temperature      Faiman model: T = T_ambient + G / (u0 + u1 * wind)
  DC power              rated power x G/1000 x (1 + gamma (T - 25)) x (1 - soiling, mismatch, wiring, availability), or an exact
                        single-diode module (``module=``) tabulated over irradiance and temperature
  inverter              quadratic loss curve (no-load, linear and quadratic terms) and AC clipping at the inverter rating
  years                 degradation per year; annual energy, specific yield (kWh/kWp), performance ratio and capacity factor

Azimuth is measured from north clockwise (180 = facing south, the choice in the northern hemisphere).  The weather is
statistical (a typical year of days drawn around the monthly clearness), not a measured data file: use it to compare
designs and orientations, not to predict a particular year.
"""
import math
from dataclasses import dataclass, field

import numpy as np

SOLAR_CONSTANT = 1367.0
MONTH_DAYS = (31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31)
MONTH_START = np.cumsum((0,) + MONTH_DAYS)[:-1]

# monthly mean ratio of the real global irradiation to the clear-sky value (January ... December, northern hemisphere)
CLIMATES = {
    "sunny": (0.70, 0.72, 0.75, 0.78, 0.80, 0.84, 0.88, 0.87, 0.82, 0.77, 0.71, 0.68),
    "temperate": (0.42, 0.48, 0.54, 0.58, 0.62, 0.64, 0.68, 0.67, 0.62, 0.52, 0.42, 0.38),
    "cloudy": (0.32, 0.38, 0.44, 0.48, 0.52, 0.54, 0.55, 0.54, 0.50, 0.42, 0.33, 0.30),
    "tropical": (0.72, 0.70, 0.68, 0.64, 0.58, 0.52, 0.50, 0.52, 0.56, 0.62, 0.68, 0.72),
}
# monthly mean ambient temperature (degC) for the same climates
TEMPERATURES = {
    "sunny": (11, 13, 16, 20, 25, 30, 34, 33, 29, 23, 16, 12),
    "temperate": (0, 2, 6, 10, 15, 18, 20, 20, 15, 10, 5, 1),
    "cloudy": (3, 4, 6, 9, 12, 15, 17, 17, 14, 10, 6, 4),
    "tropical": (26, 27, 28, 28, 27, 26, 26, 26, 26, 27, 27, 26),
}


# ------------------------------------------------------------------------------------ sun position
def sun_position(lat, lon, day, hour, tz=0.0):
    """Solar zenith and azimuth (degrees; azimuth from north, clockwise) and the declination (degrees).
    ``day`` is the day of the year (1-365), ``hour`` the local clock time in hours (arrays are fine), ``tz`` the offset from UTC."""
    day = np.asarray(day, float)
    hour = np.asarray(hour, float)
    g = 2.0 * np.pi / 365.0 * (day - 1.0 + (hour - 12.0) / 24.0)
    eqtime = 229.18 * (0.000075 + 0.001868 * np.cos(g) - 0.032077 * np.sin(g) - 0.014615 * np.cos(2 * g) - 0.040849 * np.sin(2 * g))
    decl = (0.006918 - 0.399912 * np.cos(g) + 0.070257 * np.sin(g) - 0.006758 * np.cos(2 * g) + 0.000907 * np.sin(2 * g)
            - 0.002697 * np.cos(3 * g) + 0.00148 * np.sin(3 * g))
    tst = hour * 60.0 + eqtime + 4.0 * lon - 60.0 * tz                     # true solar time (minutes)
    ha = np.radians(tst / 4.0 - 180.0)
    phi = math.radians(lat)
    cosz = np.sin(phi) * np.sin(decl) + np.cos(phi) * np.cos(decl) * np.cos(ha)
    zen = np.arccos(np.clip(cosz, -1.0, 1.0))
    az_south = np.arctan2(np.sin(ha), np.cos(ha) * np.sin(phi) - np.tan(decl) * np.cos(phi))      # from south, positive to the west
    az = (np.degrees(az_south) + 180.0) % 360.0
    return np.degrees(zen), az, np.degrees(decl)


def day_length_hours(lat, day):
    """Hours between sunrise and sunset."""
    _, _, decl = sun_position(lat, 0.0, day, 12.0)
    x = -math.tan(math.radians(lat)) * math.tan(math.radians(float(decl)))
    return 0.0 if x >= 1 else 24.0 if x <= -1 else 2.0 * math.degrees(math.acos(x)) / 15.0


def extraterrestrial(day):
    return SOLAR_CONSTANT * (1.0 + 0.033 * np.cos(2.0 * np.pi * np.asarray(day, float) / 365.0))


# ------------------------------------------------------------------------------------ irradiance
def clear_sky_ghi(zenith_deg):
    """Global horizontal irradiance under a clear sky (W/m2), Haurwitz model."""
    cosz = np.cos(np.radians(zenith_deg))
    return np.where(cosz > 0.0, 1098.0 * cosz * np.exp(-0.059 / np.maximum(cosz, 1e-3)), 0.0)


def erbs_diffuse_fraction(kt):
    kt = np.clip(kt, 0.0, 1.0)
    return np.where(kt <= 0.22, 1.0 - 0.09 * kt,
                    np.where(kt <= 0.8, 0.9511 - 0.1604 * kt + 4.388 * kt ** 2 - 16.638 * kt ** 3 + 12.336 * kt ** 4, 0.165))


def split_irradiance(ghi, zenith_deg, day):
    """Direct-normal and diffuse-horizontal irradiance from the global horizontal (Erbs)."""
    cosz = np.cos(np.radians(zenith_deg))
    e0 = extraterrestrial(day)
    kt = np.where(cosz > 0.05, ghi / np.maximum(e0 * cosz, 1e-6), 0.0)
    dhi = erbs_diffuse_fraction(kt) * ghi
    dni = np.where(cosz > 0.05, np.clip((ghi - dhi) / np.maximum(cosz, 0.05), 0.0, 1100.0), 0.0)
    return dni, dhi


def cloud_series(n, dt_min, mean=1.0, seed=1):
    """Cloud multiplier on the clear-sky irradiance: an AR(1) series (correlation time about 20 minutes) whose mean is ``mean`` and whose
    variability grows as the sky becomes partly cloudy; 1.0 is a clear day."""
    mean = float(np.clip(mean, 0.05, 1.0))
    rng = np.random.default_rng(seed + 4242)
    sd = 0.5 * math.sqrt(mean * (1.0 - mean)) + 0.01
    a = math.exp(-dt_min / 20.0)
    z = np.empty(n)
    x = rng.standard_normal()
    for k in range(n):
        x = a * x + math.sqrt(1.0 - a * a) * rng.standard_normal()
        z[k] = x
    return np.clip(mean + sd * z, 0.05, 1.05)


def plane_of_array_components(zenith_deg, azimuth_deg, dni, dhi, ghi, tilt_deg, surf_azimuth_deg, albedo=0.2, day=172):
    """Irradiance on a tilted plane split into its parts (W/m2): (beam, sky diffuse (Hay-Davies), ground reflected, cos of incidence)."""
    z = np.radians(zenith_deg)
    b = np.radians(tilt_deg)
    cosz = np.cos(z)
    cosi = np.clip(cosz * np.cos(b) + np.sin(z) * np.sin(b) * np.cos(np.radians(azimuth_deg - surf_azimuth_deg)), 0.0, 1.0)
    up = cosz > 0.0
    beam = np.where(up, dni * cosi, 0.0)
    ai = np.clip(dni / extraterrestrial(day), 0.0, 1.0)                   # anisotropy index
    rb = cosi / np.maximum(cosz, 0.087)
    sky = np.where(up, dhi * ((1.0 - ai) * (1.0 + np.cos(b)) / 2.0 + ai * rb), 0.0)
    ground = np.where(up, ghi * albedo * (1.0 - np.cos(b)) / 2.0, 0.0)
    return beam, sky, ground, cosi


def plane_of_array(zenith_deg, azimuth_deg, dni, dhi, ghi, tilt_deg, surf_azimuth_deg, albedo=0.2, day=172):
    """Irradiance on a tilted plane (W/m2): beam + Hay-Davies sky diffuse + ground reflection.  Returns (poa, cos of incidence)."""
    beam, sky, ground, cosi = plane_of_array_components(zenith_deg, azimuth_deg, dni, dhi, ghi, tilt_deg, surf_azimuth_deg, albedo, day)
    return beam + sky + ground, cosi


def tracker_angles(zenith_deg, azimuth_deg, max_rotation=60.0):
    """Single-axis tracker on a horizontal north-south axis: (tilt, surface azimuth) following the sun's east-west position."""
    z, a = np.radians(zenith_deg), np.radians(azimuth_deg)
    rot = np.degrees(np.arctan2(np.sin(z) * np.sin(a), np.cos(z)))        # + toward the east
    rot = np.clip(rot, -max_rotation, max_rotation)
    return np.abs(rot), np.where(rot >= 0.0, 90.0, 270.0)


# ------------------------------------------------------------------------------------ the system
@dataclass
class PVSystem:
    kwp: float = 10.0
    lat: float = 48.0
    lon: float = 11.0
    tz: float = 1.0
    tilt: float = 30.0
    azimuth: float = 180.0
    tracking: str = "fixed"                         # "fixed" or "single_axis" (horizontal north-south axis)
    albedo: float = 0.2
    gamma: float = -0.0040                          # power temperature coefficient (per K)
    faiman_u0: float = 25.0
    faiman_u1: float = 6.84
    wind: float = 1.5                               # m/s
    soiling: float = 0.02
    mismatch: float = 0.02
    wiring: float = 0.015
    availability: float = 0.01
    inverter_kw: float = None                       # AC rating (default: kwp / 1.15)
    inverter_losses: tuple = (0.004, 0.010, 0.012)  # no-load, linear and quadratic loss as fractions of the rating
    degradation: float = 0.005                      # per year
    module: object = field(default=None, repr=False)  # a PVModule for the exact single-diode power instead of the linear model

    def __post_init__(self):
        if self.inverter_kw is None:
            self.inverter_kw = self.kwp / 1.15
        self._table = None

    @property
    def derate(self):
        return (1 - self.soiling) * (1 - self.mismatch) * (1 - self.wiring) * (1 - self.availability)

    # ---- power
    def _dc_per_kwp(self, g, tcell):
        """DC power (kW per kWp, before the system losses) at plane irradiance g and cell temperature tcell."""
        if self.module is None:
            return g / 1000.0 * (1.0 + self.gamma * (tcell - 25.0))
        if self._table is None:
            gs, ts = np.array([0, 50, 100, 200, 300, 450, 600, 800, 1000, 1200.0]), np.array([-10, 0, 10, 25, 40, 55, 70, 85.0])
            p0 = self.module.mpp(1000.0, 25.0)[2]
            tab = np.array([[self.module.mpp(max(gv, 1.0), tv)[2] / p0 if gv > 0 else 0.0 for tv in ts] for gv in gs])
            self._table = (gs, ts, tab)
        gs, ts, tab = self._table
        gi = np.clip(g, gs[0], gs[-1])
        ti = np.clip(tcell, ts[0], ts[-1])
        ig = np.clip(np.searchsorted(gs, gi) - 1, 0, len(gs) - 2)
        it = np.clip(np.searchsorted(ts, ti) - 1, 0, len(ts) - 2)
        fg = (gi - gs[ig]) / (gs[ig + 1] - gs[ig])
        ft = (ti - ts[it]) / (ts[it + 1] - ts[it])
        return ((tab[ig, it] * (1 - fg) * (1 - ft) + tab[ig + 1, it] * fg * (1 - ft) + tab[ig, it + 1] * (1 - fg) * ft +
                 tab[ig + 1, it + 1] * fg * ft))

    def inverter(self, p_dc_kw):
        """AC power for a DC input (kW): quadratic loss curve, a start-up threshold and clipping at the AC rating."""
        pn = self.inverter_kw
        p0, c1, c2 = self.inverter_losses
        p = np.asarray(p_dc_kw, float)
        ac = p - (p0 * pn + c1 * p + c2 * p * p / pn)
        ac = np.where(p > p0 * pn, ac, 0.0)
        return np.clip(ac, 0.0, pn)

    def power(self, g_poa, t_amb):
        """(cell temperature, DC kW, AC kW) for plane irradiance and ambient temperature arrays."""
        tcell = t_amb + g_poa / (self.faiman_u0 + self.faiman_u1 * self.wind)
        dc = self._dc_per_kwp(g_poa, tcell) * self.kwp * self.derate
        return tcell, np.maximum(dc, 0.0), self.inverter(np.maximum(dc, 0.0))

    # ---- irradiance on the array
    def irradiance(self, day, hour, sky=1.0, seed=1, dt_min=10.0):
        """Sun position and irradiance for arrays of ``day`` and local ``hour``; ``sky`` is the mean cloud multiplier (1 = clear) or
        an array of multipliers."""
        zen, az, decl = sun_position(self.lat, self.lon, day, hour, self.tz)
        ghi_cs = clear_sky_ghi(zen)
        mult = sky if isinstance(sky, np.ndarray) else cloud_series(np.size(hour), dt_min, sky, seed)
        ghi = ghi_cs * np.reshape(mult, np.shape(ghi_cs)) if np.ndim(mult) else ghi_cs * mult
        dni, dhi = split_irradiance(ghi, zen, day)
        if self.tracking == "single_axis":
            tilt, surf = tracker_angles(zen, az)
        else:
            tilt, surf = self.tilt, self.azimuth
        poa, cosi = plane_of_array(zen, az, dni, dhi, ghi, tilt, surf, self.albedo, day)
        return {"zenith": zen, "azimuth": az, "ghi": ghi, "dni": dni, "dhi": dhi, "poa": poa, "cos_incidence": cosi, "ghi_clear": ghi_cs}

    # ---- a day
    def day(self, day=172, dt_min=10.0, sky=1.0, seed=1, t_mean=None, t_swing=None):
        """Simulate one day.  ``sky``: mean clearness multiplier (1 clear, 0.6 partly cloudy, 0.25 overcast); ``t_mean`` / ``t_swing``
        the mean and half-range of the ambient temperature (default: from the season)."""
        n = int(round(24 * 60 / dt_min))
        hour = (np.arange(n) + 0.5) * dt_min / 60.0
        irr = self.irradiance(day, hour, sky, seed, dt_min)
        t_amb = ambient_temperature(day, hour, self.lat, t_mean, t_swing)
        tcell, dc, ac = self.power(irr["poa"], t_amb)
        dt_h = dt_min / 60.0
        poa_kwh = float(np.sum(irr["poa"]) * dt_h / 1000.0)
        e_ac = float(np.sum(ac) * dt_h)
        return DayResult(day, hour, dt_min, irr, t_amb, tcell, dc, ac, e_ac, float(np.sum(dc) * dt_h), poa_kwh,
                         e_ac / (self.kwp * poa_kwh) if poa_kwh > 0 else 0.0)

    def power_series(self, n, dt_min, start_day=172, sky=0.85, seed=1):
        """AC power (kW) for ``n`` consecutive steps starting at midnight of ``start_day``: the days follow one another, each with its own
        cloudiness drawn around ``sky`` (used by the EV-station simulation)."""
        out = np.empty(n)
        per_day = int(round(24 * 60 / dt_min))
        rng = np.random.default_rng(seed + 31)
        k = 0
        d = 0
        while k < n:
            m = float(np.clip(rng.beta(12.0 * sky + 0.3, 12.0 * (1 - sky) + 0.3), 0.1, 1.0)) if sky < 1.0 else 1.0
            day = ((start_day - 1 + d) % 365) + 1
            res = self.day(day, dt_min, m, seed + d)
            take = min(per_day, n - k)
            out[k:k + take] = res.p_ac[:take]
            k += take
            d += 1
        return out

    # ---- a year
    def year(self, climate="temperate", dt_min=30.0, seed=1, years=1):
        """A typical year of days: each day's cloudiness is drawn (Beta distribution) around the climate's monthly mean."""
        mean_k = CLIMATES[climate] if isinstance(climate, str) else tuple(climate)
        temps = TEMPERATURES[climate] if isinstance(climate, str) else TEMPERATURES["temperate"]
        rng = np.random.default_rng(seed)
        monthly = np.zeros(12)
        poa_m, ghi_m = np.zeros(12), np.zeros(12)
        peak = 0.0
        clipped = 0.0
        dt_h = dt_min / 60.0
        n = int(round(24 * 60 / dt_min))
        hour = (np.arange(n) + 0.5) * dt_h
        for m in range(12):
            for dd in range(MONTH_DAYS[m]):
                day = int(MONTH_START[m] + dd + 1)
                mk = float(np.clip(mean_k[m], 0.1, 0.95))                              # mean ratio to the clear-sky value
                k = float(np.clip(rng.beta(3.0 * mk + 0.3, 3.0 * (1 - mk) + 0.3), 0.08, 1.0))
                irr = self.irradiance(day, hour, k, int(rng.integers(1_000_000)), dt_min)
                t_amb = ambient_temperature(day, hour, self.lat, temps[m] if self.lat >= 0 else temps[(m + 6) % 12], None)
                tcell, dc, ac = self.power(irr["poa"], t_amb)
                monthly[m] += float(np.sum(ac) * dt_h)
                poa_m[m] += float(np.sum(irr["poa"]) * dt_h / 1000.0)
                ghi_m[m] += float(np.sum(irr["ghi"]) * dt_h / 1000.0)
                peak = max(peak, float(np.max(ac)))
                clipped += float(np.sum(np.maximum(dc - self.inverter_kw, 0.0)) * dt_h)
        annual = float(monthly.sum())
        poa = float(poa_m.sum())
        e = [annual * (1 - self.degradation) ** y for y in range(years)]
        return YearResult(monthly, poa_m, ghi_m, annual, annual / self.kwp, annual / (self.kwp * poa) if poa > 0 else 0.0,
                          annual / (self.kwp * 8760.0), peak, clipped, e)


@dataclass
class DayResult:
    day: int
    hour: np.ndarray
    dt_min: float
    irradiance: dict
    t_amb: np.ndarray
    t_cell: np.ndarray
    p_dc: np.ndarray
    p_ac: np.ndarray
    energy_ac_kwh: float
    energy_dc_kwh: float
    poa_kwh_m2: float
    performance_ratio: float

    def to_text(self):
        i = self.irradiance
        return (f"day {self.day}: sun up {np.sum(i['zenith'] < 90) * self.dt_min / 60:.1f} h, peak irradiance {i['poa'].max():.0f} W/m2 on the array, "
                f"cell {self.t_cell.max():.0f} degC at the peak, AC energy {self.energy_ac_kwh:.1f} kWh, peak {self.p_ac.max():.2f} kW, "
                f"performance ratio {self.performance_ratio:.2f}")


@dataclass
class YearResult:
    monthly_kwh: np.ndarray
    poa_monthly_kwh_m2: np.ndarray
    ghi_monthly_kwh_m2: np.ndarray
    annual_kwh: float
    specific_yield: float               # kWh per kWp
    performance_ratio: float
    capacity_factor: float
    peak_kw: float
    clipped_kwh: float
    lifetime_kwh: list

    def to_text(self):
        names = "Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec".split()
        rows = [f"{'':<6}" + "".join(f"{m:>8}" for m in names), f"{'kWh':<6}" + "".join(f"{v:>8.0f}" for v in self.monthly_kwh),
                f"annual {self.annual_kwh:,.0f} kWh = {self.specific_yield:,.0f} kWh/kWp, performance ratio {self.performance_ratio:.2f}, "
                f"capacity factor {100 * self.capacity_factor:.1f} %, peak {self.peak_kw:.2f} kW, global horizontal "
                f"{self.ghi_monthly_kwh_m2.sum():,.0f} kWh/m2, in the array plane {self.poa_monthly_kwh_m2.sum():,.0f} kWh/m2"]
        if self.clipped_kwh > 0:
            rows.append(f"inverter clipping loses {self.clipped_kwh:,.0f} kWh ({100 * self.clipped_kwh / max(self.annual_kwh, 1):.1f} %)")
        return "\n".join(rows)


def ambient_temperature(day, hour, lat, t_mean=None, t_swing=None):
    """Ambient temperature (degC): a seasonal mean plus a daily cosine peaking at 15:00."""
    day = np.asarray(day, float)
    if t_mean is None:
        season = np.sin(2.0 * np.pi * (day - 80.0) / 365.0) * (1.0 if lat >= 0 else -1.0)
        t_mean = 12.0 + 10.0 * season * min(1.0, abs(lat) / 40.0 + 0.3) - 0.15 * (abs(lat) - 40.0)
    if t_swing is None:
        t_swing = 5.0
    return t_mean + t_swing * np.cos(2.0 * np.pi * (np.asarray(hour, float) - 15.0) / 24.0)


def optimize_tilt(system, tilts=None, azimuths=None, climate="temperate", dt_min=60.0):
    """Annual AC energy against tilt (and azimuth): returns (best tilt, best azimuth, table of (tilt, azimuth, kWh/kWp))."""
    tilts = list(range(0, 91, 5)) if tilts is None else tilts
    azimuths = (system.azimuth,) if azimuths is None else azimuths
    table = []
    for az in azimuths:
        for tl in tilts:
            s = _variant(system, tilt=float(tl), azimuth=float(az), tracking="fixed")
            table.append((float(tl), float(az), s.year(climate, dt_min).specific_yield))
    best = max(table, key=lambda r: r[2])
    return best[0], best[1], table


def _variant(system, **changes):
    d = {k: v for k, v in system.__dict__.items() if not k.startswith("_")}
    d.update(changes)
    return PVSystem(**d)


# ------------------------------------------------------------------------------------ plots
def plot_day(result, save=None, show=False):
    """Irradiance, power and cell temperature of a simulated day."""
    from .plotstyle import CURVES, style
    import matplotlib
    if not show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    with style():
        fig, (a1, a2) = plt.subplots(2, 1, figsize=(9, 6), sharex=True)
        h, irr = result.hour, result.irradiance
        a1.plot(h, irr["ghi"], color=CURVES[7], label="global horizontal")
        a1.plot(h, irr["poa"], color=CURVES[0], label="array plane")
        a1.set_ylabel("irradiance (W/m2)")
        a1.legend(loc="upper right")
        a1.set_title(f"Day {result.day}: {result.energy_ac_kwh:.1f} kWh, performance ratio {result.performance_ratio:.2f}")
        a2.plot(h, result.p_dc, color=CURVES[3], label="DC")
        a2.plot(h, result.p_ac, color=CURVES[2], label="AC")
        a2.set_ylabel("power (kW)")
        a2.set_xlabel("hour")
        t2 = a2.twinx()
        t2.plot(h, result.t_cell, color=CURVES[1], lw=1, alpha=0.8)
        t2.set_ylabel("cell temperature (degC)", color=CURVES[1])
        t2.spines["right"].set_visible(True)
        a2.legend(loc="upper right")
        fig.tight_layout()
        if save:
            fig.savefig(save, dpi=140)
        if show:
            plt.show()
        plt.close(fig)


def plot_year(result, save=None, show=False):
    """Monthly energy bars with the in-plane irradiation."""
    from .plotstyle import CURVES, style
    import matplotlib
    if not show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    with style():
        fig, ax = plt.subplots(figsize=(9, 4.2))
        names = "Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec".split()
        ax.bar(names, result.monthly_kwh, color=CURVES[0])
        ax.set_ylabel("AC energy (kWh)")
        ax.set_title(f"{result.annual_kwh:,.0f} kWh a year, {result.specific_yield:,.0f} kWh/kWp, performance ratio "
                     f"{result.performance_ratio:.2f}")
        ax.grid(axis="x", visible=False)
        fig.tight_layout()
        if save:
            fig.savefig(save, dpi=140)
        if show:
            plt.show()
        plt.close(fig)


def plot_curves(module, conditions=((1000, 25), (800, 25), (600, 25), (400, 25), (200, 25)), save=None, show=False, shaded=None):
    """I-V and P-V curves of a module for several (irradiance, cell temperature) conditions; ``shaded`` (a list of substring
    irradiances) adds the partial-shading curve with its power peaks."""
    from .plotstyle import CURVES, style
    import matplotlib
    if not show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    with style():
        fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 4.4))
        for k, (g, t) in enumerate(conditions):
            v, i = module.iv_curve(g, t)
            c = CURVES[k % len(CURVES)]
            a1.plot(v, i, color=c, label=f"{g:g} W/m2, {t:g} degC")
            a2.plot(v, v * i, color=c)
            vm, im, pm = module.mpp(g, t)
            a1.plot([vm], [im], "o", color=c, ms=4)
            a2.plot([vm], [pm], "o", color=c, ms=4)
        if shaded is not None:
            v, i = module.string_curve(shaded, conditions[0][1])
            m = v >= 0
            a1.plot(v[m], i[m], "--", color="#475569", label="partly shaded")
            a2.plot(v[m], (v * i)[m], "--", color="#475569")
            for vp, pp in peaks(v[m], (v * i)[m]):
                a2.plot([vp], [pp], "v", color="#475569", ms=6)
        a1.set_xlabel("voltage (V)")
        a1.set_ylabel("current (A)")
        a2.set_xlabel("voltage (V)")
        a2.set_ylabel("power (W)")
        a1.legend(loc="lower left")
        fig.tight_layout()
        if save:
            fig.savefig(save, dpi=140)
        if show:
            plt.show()
        plt.close(fig)


from .pv import peaks  # noqa: E402  (used by plot_curves)
