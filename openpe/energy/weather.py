"""Hourly weather for solar simulations: read real data files or generate a typical year.

    w = read_epw("Munich.epw")                    # EnergyPlus weather file (TMY from Climate.OneBuilding, PVGIS, Meteonorm ...)
    w = read_csv("pvgis_hourly.csv")              # PVGIS hourly export, NSRDB / TMY3 style csv, or any csv with named columns
    w = synthetic(lat=48.1, lon=11.6, tz=1, climate="temperate", seed=1)   # no file: a statistical typical year
    w.summary()                                   # annual and monthly irradiation, temperature

Convention: sample ``k`` (0 ... 8759) is the mean over the hour from ``k`` to ``k+1`` local standard time, and the sun is evaluated
at the middle of the hour.  Leap years lose 29 February.  Irradiances are W/m2, temperature degC, wind m/s.
EPW files give the hour *ending* at the stamp (hour 1 = 00:00-01:00), which is the same convention shifted by one label.
"""
import math
from dataclasses import dataclass, field

import numpy as np

from .solar import CLIMATES, TEMPERATURES, MONTH_DAYS, clear_sky_ghi, split_irradiance, sun_position

HOURS = 8760
DAY = np.repeat(np.arange(1, 366), 24)
HOUR = np.tile(np.arange(24, dtype=float), 365)
MONTH = np.concatenate([np.full(d * 24, m) for m, d in enumerate(MONTH_DAYS)])


@dataclass
class Weather:
    name: str
    lat: float
    lon: float
    tz: float
    elevation: float
    ghi: np.ndarray
    dni: np.ndarray
    dhi: np.ndarray
    temp: np.ndarray
    wind: np.ndarray
    source: str = "synthetic"
    meta: dict = field(default_factory=dict)

    def __post_init__(self):
        for k in ("ghi", "dni", "dhi", "temp", "wind"):
            a = np.asarray(getattr(self, k), float)
            if a.shape != (HOURS,):
                raise ValueError(f"weather {k}: expected {HOURS} hourly values, got {a.shape}")
            setattr(self, k, a)

    def solar_position(self):
        """(zenith, azimuth) in degrees for every hour (the sun at the middle of the hour)."""
        z, a, _ = sun_position(self.lat, self.lon, DAY, HOUR + 0.5, self.tz)
        return np.asarray(z), np.asarray(a)

    def monthly(self):
        """Monthly mean of each quantity: irradiation in kWh/m2 for ghi, dni, dhi; mean for temp and wind."""
        out = {}
        for k in ("ghi", "dni", "dhi"):
            out[k] = np.array([getattr(self, k)[MONTH == m].sum() / 1000.0 for m in range(12)])
        for k in ("temp", "wind"):
            out[k] = np.array([getattr(self, k)[MONTH == m].mean() for m in range(12)])
        return out

    def summary(self):
        m = self.monthly()
        names = "Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec".split()
        rows = [f"{self.name}: lat {self.lat:g}, lon {self.lon:g}, time zone {self.tz:+g}, elevation {self.elevation:g} m, {self.source}",
                f"{'':<10}" + "".join(f"{n:>7}" for n in names),
                f"{'GHI kWh/m2':<10}" + "".join(f"{v:>7.0f}" for v in m["ghi"]),
                f"{'DNI kWh/m2':<10}" + "".join(f"{v:>7.0f}" for v in m["dni"]),
                f"{'DHI kWh/m2':<10}" + "".join(f"{v:>7.0f}" for v in m["dhi"]),
                f"{'T degC':<10}" + "".join(f"{v:>7.1f}" for v in m["temp"]),
                f"annual: GHI {self.ghi.sum() / 1000:,.0f} kWh/m2, DNI {self.dni.sum() / 1000:,.0f}, DHI {self.dhi.sum() / 1000:,.0f}, "
                f"mean temperature {self.temp.mean():.1f} degC, mean wind {self.wind.mean():.1f} m/s"]
        return "\n".join(rows)

    def check(self):
        """Warnings about unphysical data: negative values, irradiance at night, GHI that disagrees with DNI and DHI."""
        out = []
        z, _ = self.solar_position()
        night = z > 90
        if np.any(self.ghi < -1):
            out.append("negative GHI values")
        if np.any(self.ghi[night] > 20):
            out.append(f"{int((self.ghi[night] > 20).sum())} night hours with GHI above 20 W/m2 (a time-zone or hour-convention error?)")
        day = z < 80
        closure = self.dni[day] * np.cos(np.radians(z[day])) + self.dhi[day]
        err = np.abs(closure - self.ghi[day]).sum() / max(self.ghi[day].sum(), 1.0)
        if err > 0.1:
            out.append(f"GHI differs from DNI cos(z) + DHI by {100 * err:.0f} % on average")
        return out


# ------------------------------------------------------------------------------------ synthetic year
def synthetic(lat=48.0, lon=11.0, tz=1.0, climate="temperate", seed=1, elevation=0.0, name=None):
    """A statistical typical year: the clear-sky model times a daily clearness (Beta around the monthly mean of ``climate``) and a
    within-day cloud series, a seasonal and daily temperature cycle and a wind speed.  ``climate`` is a name from
    ``solar.CLIMATES`` or 12 monthly clear-sky ratios."""
    mean_k = CLIMATES[climate] if isinstance(climate, str) else tuple(climate)
    temps = TEMPERATURES[climate] if isinstance(climate, str) else TEMPERATURES["temperate"]
    if lat < 0:
        mean_k = tuple(mean_k[(m + 6) % 12] for m in range(12))
        temps = tuple(temps[(m + 6) % 12] for m in range(12))
    rng = np.random.default_rng(seed)
    z, a, _ = sun_position(lat, lon, DAY, HOUR + 0.5, tz)
    ghi_cs = np.asarray(clear_sky_ghi(z))
    mult = np.ones(HOURS)
    t_amb = np.empty(HOURS)
    wind = np.empty(HOURS)
    for d in range(365):
        m = int(MONTH[d * 24])
        mk = float(np.clip(mean_k[m], 0.1, 0.95))
        k = float(np.clip(rng.beta(12.0 * mk + 0.3, 12.0 * (1 - mk) + 0.3), 0.1, 1.0))
        sd = 0.5 * math.sqrt(k * (1.0 - k)) + 0.01
        x = rng.standard_normal()
        for h in range(24):
            x = 0.6 * x + 0.8 * rng.standard_normal()
            mult[d * 24 + h] = np.clip(k + sd * x, 0.05, 1.05)
        # temperature: monthly mean, a slow day-to-day anomaly (cooler on cloudy days) and a 5 K daily swing peaking at 15:00
        anomaly = 4.0 * (k - mk) + rng.normal(0, 1.5)
        swing = 3.0 + 4.0 * k
        h = np.arange(24) + 0.5
        t_amb[d * 24:(d + 1) * 24] = temps[m] + anomaly + swing * np.cos(2 * np.pi * (h - 15.0) / 24.0)
        wind[d * 24:(d + 1) * 24] = np.clip(rng.gamma(4.0, 0.8) * (1 + 0.3 * np.sin(2 * np.pi * (h - 14) / 24)), 0.2, 25.0)
    ghi = ghi_cs * mult
    dni, dhi = split_irradiance(ghi, z, DAY)
    return Weather(name or f"synthetic {climate}", lat, lon, tz, elevation, ghi, np.asarray(dni), np.asarray(dhi), t_amb, wind,
                   source=f"statistical typical year (seed {seed})")


def synthetic_years(n, **kw):
    """``n`` independent synthetic years (different seeds) for an interannual-variability estimate."""
    seed = kw.pop("seed", 1)
    return [synthetic(seed=seed + 101 * k, **kw) for k in range(n)]


# ------------------------------------------------------------------------------------ files
def _to_8760(arrs, n_rows, leap_skip_after=None):
    """Bring a column set to 8760 rows: drop 29 February of a leap year, or fail when the length is wrong."""
    if n_rows == HOURS:
        return arrs
    if n_rows == 8784:
        keep = np.ones(n_rows, bool)
        keep[(31 + 28) * 24:(31 + 29) * 24] = False
        return [a[keep] for a in arrs]
    raise ValueError(f"expected 8760 (or 8784) hourly rows, found {n_rows}")


def read_epw(path):
    """Read an EnergyPlus weather (EPW) file."""
    with open(path, encoding="utf-8", errors="replace") as fh:
        lines = fh.read().splitlines()
    head = lines[0].split(",")
    if head[0].strip().upper() != "LOCATION" or len(head) < 10:
        raise ValueError(f"{path}: not an EPW file (no LOCATION header)")
    name = ", ".join(x.strip() for x in (head[1], head[3]) if x.strip() not in ("", "-")) or "EPW"
    lat, lon, tz, elev = (float(head[k]) for k in (6, 7, 8, 9))
    rows = [ln.split(",") for ln in lines[8:] if ln.strip()]
    if not rows or len(rows[0]) < 22:
        raise ValueError(f"{path}: EPW data section is missing or short")
    col = lambda k: np.array([float(r[k]) for r in rows])        # noqa: E731
    temp, ghi, dni, dhi, wind = col(6), col(13), col(14), col(15), col(21)
    ghi, dni, dhi, temp, wind = _to_8760([ghi, dni, dhi, temp, wind], len(rows))
    return Weather(name, lat, lon, tz, elev, np.clip(ghi, 0, None), np.clip(dni, 0, None), np.clip(dhi, 0, None), temp, wind,
                   source=f"EPW file {path}")


def write_epw(weather, path, year=2001):
    """Write the weather as an EPW file (the fields a PV simulation needs; the rest is filled with the missing-data values)."""
    w = weather
    out = [f"LOCATION,{w.name},-,-,{w.source},0,{w.lat:.4f},{w.lon:.4f},{w.tz:g},{w.elevation:g}",
           "DESIGN CONDITIONS,0", "TYPICAL/EXTREME PERIODS,0", "GROUND TEMPERATURES,0", "HOLIDAYS/DAYLIGHT SAVINGS,No,0,0,0",
           "COMMENTS 1,written by OpenPE", "COMMENTS 2,", "DATA PERIODS,1,1,Data,Sunday, 1/ 1,12/31"]
    k = 0
    for m, nd in enumerate(MONTH_DAYS):
        for d in range(nd):
            for h in range(24):
                f = [year, m + 1, d + 1, h + 1, 60, "?9?9?9?9E0?9?9?9?9?9?9?9?9?9?9?9?9?9?9?9*9*9?9?9", f"{w.temp[k]:.1f}", "0", "50", "101325",
                     "9999", "9999", "300", f"{w.ghi[k]:.0f}", f"{w.dni[k]:.0f}", f"{w.dhi[k]:.0f}", "999999", "999999", "999999", "9999",
                     "0", f"{w.wind[k]:.1f}"]
                out.append(",".join(str(x) for x in f))
                k += 1
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(out) + "\n")


_ALIASES = {
    "ghi": ("ghi", "g(h)", "gh", "global horizontal irradiance", "ghi (w/m2)", "ghi_wm2", "global_horizontal"),
    "dni": ("dni", "gb(n)", "dn", "direct normal irradiance", "dni (w/m2)", "direct_normal"),
    "dhi": ("dhi", "gd(h)", "df", "diffuse horizontal irradiance", "dhi (w/m2)", "diffuse_horizontal"),
    "temp": ("temp", "t2m", "temperature", "temp_air", "tamb", "air temperature", "dry bulb", "t_amb", "temperature (c)", "tdry"),
    "wind": ("wind", "ws10m", "wind_speed", "ws", "windspeed", "wind speed", "wind speed (m/s)", "wspd"),
}


def read_csv(path, lat=None, lon=None, tz=None, elevation=0.0, name=None, columns=None, delimiter=","):
    """Read hourly weather from a CSV: a PVGIS hourly export (metadata lines, then ``time,P,G(i),H_sun,T2m,WS10m ...`` with ``G(h)``,
    ``Gb(n)``, ``Gd(h)`` when radiation components are requested), an NSRDB / TMY3 style file, or any file with a header naming GHI, DNI,
    DHI, temperature and wind.  ``columns`` maps ``{"ghi": "my_col", ...}``.  Latitude and longitude are read from a PVGIS header when
    present, otherwise pass them.  When only GHI is available the direct and diffuse parts are derived with the Erbs correlation."""
    with open(path, encoding="utf-8", errors="replace", newline="") as fh:
        lines = fh.read().splitlines()
    meta = {}
    for ln in lines[:30]:
        for key, names in (("lat", ("latitude (decimal degrees):", "latitude:")), ("lon", ("longitude (decimal degrees):", "longitude:")),
                           ("elevation", ("elevation (m):", "elevation:"))):
            low = ln.lower()
            for nm in names:
                if low.startswith(nm):
                    try:
                        meta[key] = float(ln.split(":")[1].split(delimiter)[0].strip())
                    except ValueError:
                        pass
    hdr_i = None
    for i, ln in enumerate(lines):
        cells = [c.strip().lower() for c in ln.split(delimiter)]
        if sum(any(c == a for a in al) for c in cells for al in _ALIASES.values()) >= 2:
            hdr_i = i
            break
    if hdr_i is None:
        raise ValueError(f"{path}: no header line naming ghi / dni / dhi / temperature columns")
    header = [c.strip() for c in lines[hdr_i].split(delimiter)]
    idx = {}
    for key, al in _ALIASES.items():
        if columns and key in columns:
            idx[key] = [h.lower() for h in header].index(columns[key].lower())
            continue
        for j, h in enumerate(header):
            if h.lower() in al:
                idx[key] = j
                break
    rows = []
    for ln in lines[hdr_i + 1:]:
        cells = ln.split(delimiter)
        if len(cells) < len(header) or not cells[0].strip():
            continue
        try:
            rows.append([float(cells[idx[k]]) if k in idx else float("nan") for k in ("ghi", "dni", "dhi", "temp", "wind")])
        except ValueError:
            continue                                                 # footer or text line
    if not rows:
        raise ValueError(f"{path}: no numeric data rows")
    data = np.array(rows)
    ghi, dni, dhi, temp, wind = _to_8760([data[:, k] for k in range(5)], len(data))
    lat = meta.get("lat") if lat is None else lat
    lon = meta.get("lon") if lon is None else lon
    if lat is None or lon is None:
        raise ValueError(f"{path}: give lat= and lon= (not found in the file header)")
    tz = round(lon / 15.0) if tz is None else tz
    w = Weather(name or path.replace("\\", "/").split("/")[-1], lat, lon, tz, meta.get("elevation", elevation),
                np.nan_to_num(ghi), dni, dhi, np.where(np.isnan(temp), 15.0, temp), np.where(np.isnan(wind), 2.0, wind),
                source=f"csv file {path}")
    z, _ = w.solar_position()
    if np.all(np.isnan(w.dni)) or np.all(np.isnan(w.dhi)):
        w.dni, w.dhi = split_irradiance(np.clip(w.ghi, 0, None), z, DAY)
    elif np.all(np.isnan(w.ghi)) or np.nanmax(w.ghi) == 0:
        w.ghi = np.nan_to_num(w.dni) * np.cos(np.radians(z)).clip(0) + np.nan_to_num(w.dhi)
    w.dni, w.dhi = np.nan_to_num(w.dni), np.nan_to_num(w.dhi)
    w.ghi, w.dni, w.dhi = np.clip(w.ghi, 0, None), np.clip(w.dni, 0, None), np.clip(w.dhi, 0, None)
    return w


def load(path, **kw):
    """Read an ``.epw`` or ``.csv`` weather file by its extension."""
    p = str(path).lower()
    return read_epw(path) if p.endswith(".epw") else read_csv(path, **kw)
