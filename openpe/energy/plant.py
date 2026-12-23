"""Detailed photovoltaic plant simulation on hourly weather, with a loss tree and bankable-style uncertainty.

    from openpe import pvdb, weather
    from openpe.plant import PVPlant
    w = weather.read_epw("Munich.epw")                      # or weather.synthetic(...)
    plant = PVPlant(pvdb.module("550 W bifacial"), pvdb.inverter("100 kW"), n_series=26, n_strings=40, n_inverters=2,
                    tilt=20, azimuth=180, gcr=0.4, layout="landscape")
    r = plant.run(w)
    print(r.to_text())                                      # energy, performance ratio, loss tree, P50 / P90
    r.to_html("report.html")                                # the same as a one-page report with charts

What is modelled, hour by hour
  transposition   Hay-Davies sky diffuse, beam and ground-reflected light on a fixed or single-axis (back-tracking) plane
  shading         horizon profile (beam blocked, sky diffuse reduced); row-to-row shading for fixed rows from the ground-coverage ratio, as
                  a linear area loss or with the module's bypass-diode substrings ("portrait" loses all the beam, "landscape" loses it
                  substring by substring); the diffuse sky view blocked by the neighbouring row
  optical         incidence-angle modifier (ASHRAE, with the Brandemuehl-Beckman effective angles for diffuse and ground light),
                  monthly soiling and snow
  bifacial        rear irradiance from the ground albedo (view factor, ground shading by the rows) and the sky behind the module, the
                  structure shadow and a rear mismatch loss, times the module's bifaciality
  electrical      single-diode module power against irradiance and cell temperature (low-light and temperature behaviour included),
                  Faiman cell temperature calibrated to the module's NOCT, light-induced degradation, module quality, mismatch, DC ohmic
  conversion      inverter loss curve fitted to the datasheet efficiencies, AC clipping, AC cable, transformer, availability
The loss tree lists every step between the horizontal irradiation and the energy fed to the grid.  Uncertainty combines the usual
independent terms (interannual variability, irradiation data, model) into P50, P75, P90, P95 and P99.
Not modelled: spectral effects, a ray-traced rear side, mismatch from partial shading of a single string beyond the substring rules above,
the MPPT voltage window (checked at design time in ``solarlayout``).
"""
import base64
import io
import math
from dataclasses import dataclass, field

import numpy as np

from .solar import plane_of_array_components, tracker_angles
from .weather import DAY, MONTH, HOURS, Weather

_TABLES = {}
MONTH_NAMES = "Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec".split()
G_GRID = np.array([0, 25, 50, 100, 150, 200, 300, 400, 500, 600, 700, 800, 900, 1000, 1100, 1200, 1400.0])
T_GRID = np.array([-20, -10, 0, 10, 20, 30, 40, 50, 60, 70, 80, 90.0])


def module_power_table(module_data):
    """Power of one module (W) on a grid of irradiance and cell temperature, from the single-diode model: shape (len(G_GRID), len(T_GRID))."""
    key = (module_data.name, module_data.voc, module_data.isc, module_data.vmp, module_data.imp, module_data.cells, module_data.kv, module_data.ki)
    if key not in _TABLES:
        m = module_data.pv_module()
        tab = np.zeros((len(G_GRID), len(T_GRID)))
        for i, g in enumerate(G_GRID):
            if g > 0:
                for j, t in enumerate(T_GRID):
                    tab[i, j] = m.mpp(max(g, 1.0), t)[2]
        _TABLES[key] = tab
    return _TABLES[key]


def interp_power(table, g, t):
    """Bilinear interpolation in the power table (g, t arrays)."""
    gi = np.clip(g, G_GRID[0], G_GRID[-1])
    ti = np.clip(t, T_GRID[0], T_GRID[-1])
    ig = np.clip(np.searchsorted(G_GRID, gi) - 1, 0, len(G_GRID) - 2)
    it = np.clip(np.searchsorted(T_GRID, ti) - 1, 0, len(T_GRID) - 2)
    fg = (gi - G_GRID[ig]) / (G_GRID[ig + 1] - G_GRID[ig])
    ft = (ti - T_GRID[it]) / (T_GRID[it + 1] - T_GRID[it])
    return (table[ig, it] * (1 - fg) * (1 - ft) + table[ig + 1, it] * fg * (1 - ft) + table[ig, it + 1] * (1 - fg) * ft +
            table[ig + 1, it + 1] * fg * ft)


# ------------------------------------------------------------------------------------ geometry and optics
def row_shading_fraction(elev_deg, az_deg, surf_az_deg, tilt_deg, gcr):
    """Fraction of a row's slant length shaded by the row in front (infinite rows), 0 ... 1, for the sun at elevation and azimuth."""
    elev = np.radians(np.clip(elev_deg, 0.1, 90.0))
    d = np.radians(az_deg - surf_az_deg)
    cosd = np.cos(d)
    b = math.radians(tilt_deg)
    front = (cosd > 0.02) & (elev_deg > 0)
    prof = np.arctan2(np.tan(elev), np.maximum(cosd, 1e-3))          # profile angle in the plane across the rows
    cot = 1.0 / np.tan(np.clip(prof, 1e-3, np.pi / 2))
    f = 1.0 - 1.0 / (gcr * (math.cos(b) + math.sin(b) * cot))
    return np.where(front, np.clip(f, 0.0, 1.0), 0.0)


def diffuse_row_factor(tilt_deg, gcr, points=9):
    """Fraction of the isotropic sky diffuse light that reaches a row after the row in front blocks part of the sky (mean over the slant)."""
    b = math.radians(tilt_deg)
    if gcr <= 0 or tilt_deg <= 0:
        return 1.0
    unobstructed = (1 + math.cos(b)) / 2
    acc = 0.0
    for u in (np.arange(points) + 0.5) / points:                      # position along the slant, 0 = lower edge (slant length 1)
        dx = (-1.0 / gcr + math.cos(b)) - u * math.cos(b)             # to the top edge of the front row, pitch = 1/gcr
        dz = (1 - u) * math.sin(b)
        psi = math.atan2(dz, dx)                                      # angle from the horizon behind the rows, through the zenith
        blocked = max(0.0, (math.cos(psi - b) + math.cos(b)) / 2)
        acc += max(0.0, unobstructed - blocked)
    return float(acc / points / unobstructed)


def iam_ashrae(cos_inc, b0=0.05):
    ci = np.clip(cos_inc, 1e-3, 1.0)
    return np.where(cos_inc > 0.02, np.clip(1.0 - b0 * (1.0 / ci - 1.0), 0.0, 1.0), 0.0)


def iam_diffuse(tilt_deg, b0=0.05):
    """IAM for isotropic sky and ground light from their effective incidence angles (Brandemuehl and Beckman)."""
    t = tilt_deg
    th_sky = 59.7 - 0.1388 * t + 0.001497 * t * t
    th_gnd = 90.0 - 0.5788 * t + 0.002693 * t * t
    f = lambda th: float(np.clip(1.0 - b0 * (1.0 / math.cos(math.radians(th)) - 1.0), 0.0, 1.0))   # noqa: E731
    return f(th_sky), f(th_gnd)


def horizon_elevation(az_deg, profile):
    """Horizon elevation (degrees) at each azimuth from a list of (azimuth, elevation) points, interpolated around the compass."""
    if not profile:
        return np.zeros_like(np.asarray(az_deg, float))
    pts = sorted((float(a) % 360.0, float(e)) for a, e in profile)
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    xs = [xs[-1] - 360.0] + xs + [xs[0] + 360.0]
    ys = [ys[-1]] + ys + [ys[0]]
    return np.interp(np.asarray(az_deg, float) % 360.0, xs, ys)


# ------------------------------------------------------------------------------------ the plant
@dataclass
class PVPlant:
    module: object                       # pvdb.ModuleData
    inverter: object                     # pvdb.InverterData
    n_series: int = 20                   # modules per string
    n_strings: int = 10                  # strings in the whole plant
    n_inverters: int = 1
    tilt: float = 25.0
    azimuth: float = 180.0               # from north; 180 faces south, 0 north (southern hemisphere)
    tracking: str = "fixed"              # "fixed" or "single_axis" (horizontal north-south axis, back-tracking)
    gcr: float = None                    # ground coverage ratio (module slant length / row pitch); None: no row-to-row shading
    layout: str = "landscape"            # shading: "linear", "landscape" (substrings stacked across the shade) or "portrait"
    horizon: list = None                 # [(azimuth, elevation), ...] in degrees
    albedo: float = 0.2
    iam_b0: float = 0.05
    soiling: object = 0.02               # fraction, or 12 monthly fractions
    snow: object = 0.0                   # fraction lost to snow cover, or 12 monthly fractions
    mismatch: float = 0.01
    dc_ohmic: float = 0.015              # loss at the STC array power
    ac_ohmic: float = 0.005              # loss at the rated AC power
    transformer: tuple = (0.0, 0.0)      # (no-load, full-load) loss as fractions of the AC rating; (0, 0): connected at the inverter voltage
    availability: float = 0.01
    rear_shading: float = 0.05           # bifacial: structure and junction-box shadow on the back
    rear_mismatch: float = 0.05          # bifacial: irradiance non-uniformity on the rear side
    wind_factor: float = 1.0
    u1: float = 6.84                     # Faiman wind term (W/m2/K per m/s)
    name: str = "PV plant"

    def __post_init__(self):
        if self.tracking not in ("fixed", "single_axis"):
            raise ValueError("tracking must be 'fixed' or 'single_axis'")
        if self.layout not in ("linear", "landscape", "portrait"):
            raise ValueError("layout must be 'linear', 'landscape' or 'portrait'")
        if self.gcr is not None and not 0 < self.gcr < 1:
            raise ValueError("gcr must be between 0 and 1")

    # ---- sizes
    @property
    def n_modules(self):
        return self.n_series * self.n_strings

    @property
    def kwp(self):
        return self.n_modules * self.module.pmax / 1000.0

    @property
    def ac_kw(self):
        return self.n_inverters * self.inverter.pac_kw

    @property
    def dc_ac_ratio(self):
        return self.kwp / self.ac_kw

    @property
    def area(self):
        return self.n_modules * (self.module.area or 0.0)

    def _monthly(self, v):
        a = np.broadcast_to(np.asarray(v, float), (12,)) if np.ndim(v) == 0 else np.asarray(v, float)
        if a.shape != (12,):
            raise ValueError("expected a fraction or 12 monthly fractions")
        return a[MONTH]

    # ---- simulation
    def run(self, w: Weather):
        mod, inv = self.module, self.inverter
        dt_h = 1.0
        z, az = w.solar_position()
        elev = 90.0 - z
        up = z < 90.0
        ghi, dni, dhi = w.ghi, w.dni, w.dhi
        if self.tracking == "single_axis":
            tilt, surf = tracker_angles(z, az)
        else:
            tilt, surf = self.tilt, self.azimuth
        beam, sky, ground, cosi = plane_of_array_components(z, az, dni, dhi, ghi, tilt, surf, self.albedo, DAY)
        poa0 = beam + sky + ground                                        # incident, no shading, no optical loss

        # shading ------------------------------------------------------------------
        hor = horizon_elevation(az, self.horizon)
        beam_vis = np.where(elev > hor, 1.0, 0.0)
        sky_hor = 1.0 - float(np.mean(np.sin(np.radians(np.clip(horizon_elevation(np.arange(0, 360, 5.0), self.horizon), 0, 90))) ** 2))
        beam1, sky1 = beam * beam_vis, sky * sky_hor
        ground1 = ground
        if self.gcr is not None and self.tracking == "fixed":
            f = row_shading_fraction(elev, az, surf, self.tilt, self.gcr)
            if self.layout == "linear":
                lost = f
            elif self.layout == "portrait":
                lost = np.where(f > 0, 1.0, 0.0)
            else:
                k = max(int(mod.substrings), 1)
                lost = np.ceil(f * k - 1e-9) / k
            row_loss_beam = beam1 * lost
            sky_row = diffuse_row_factor(self.tilt, self.gcr)
            row_loss_sky = sky1 * (1.0 - sky_row)
            beam2, sky2 = beam1 - row_loss_beam, sky1 - row_loss_sky
        else:
            beam2, sky2 = beam1, sky1

        # optical ----------------------------------------------------------------------
        iam_b = iam_ashrae(cosi, self.iam_b0)
        tl = float(np.mean(tilt)) if self.tracking == "single_axis" else self.tilt
        iam_s, iam_g = iam_diffuse(tl, self.iam_b0)
        beam3, sky3, ground3 = beam2 * iam_b, sky2 * iam_s, ground1 * iam_g
        clean = (1.0 - self._monthly(self.soiling)) * (1.0 - self._monthly(self.snow))
        front = (beam3 + sky3 + ground3) * clean

        # bifacial rear side --------------------------------------------------------------
        bif = float(mod.bifaciality)
        if bif > 0:
            cb = np.cos(np.radians(tilt))
            gfac = 1.0 - 0.7 * (self.gcr if self.gcr is not None else 0.3)
            rear = (self.albedo * ghi * (1.0 + cb) / 2.0 * gfac + dhi * (1.0 - cb) / 2.0 * (1.0 - (self.gcr or 0.0) * 0.5))
            rear = np.where(up, rear, 0.0) * (1.0 - self.rear_shading)
            rear_eff = bif * rear * (1.0 - self.rear_mismatch) * clean
        else:
            rear_eff = np.zeros(HOURS)
        g_tot = front + rear_eff

        # cell temperature, DC power -----------------------------------------------------------
        u0 = max(800.0 / max(mod.noct - 20.0, 5.0) - self.u1, 10.0)
        absorbed = front + rear_eff
        tcell = w.temp + absorbed / (u0 + self.u1 * w.wind * self.wind_factor)
        table = module_power_table(mod)
        p_mod = interp_power(table, g_tot, tcell)
        p_mod25 = interp_power(table, g_tot, np.full(HOURS, 25.0))
        n = self.n_modules
        p_stc_array = n * mod.pmax / 1000.0
        e = lambda x: float(np.sum(x) * dt_h)                                                   # noqa: E731
        kwp = self.kwp
        p_irr = np.where(g_tot > 0, n * p_mod25 / 1000.0, 0.0)
        p_temp = np.where(g_tot > 0, n * p_mod / 1000.0, 0.0)
        lid_f = 1.0 - mod.lid
        qual_f = 1.0 + mod.tolerance
        mis_f = 1.0 - self.mismatch
        p1 = p_temp * lid_f
        p2 = p1 * qual_f
        p3 = p2 * mis_f
        p4 = p3 * (1.0 - self.dc_ohmic * (p3 / p_stc_array) ** 2)
        p_dc = np.maximum(p4, 0.0)

        # conversion ---------------------------------------------------------------------------
        pn = inv.pac_kw * self.n_inverters
        p0, c1, c2 = inv.losses
        per = p_dc / self.n_inverters
        unclipped = per - (p0 * inv.pac_kw + c1 * per + c2 * per * per / inv.pac_kw)
        unclipped = np.where(per > p0 * inv.pac_kw, unclipped, 0.0) * self.n_inverters
        p_ac_inv = np.minimum(unclipped, pn)
        p_ac = p_ac_inv * (1.0 - self.ac_ohmic * (p_ac_inv / pn) ** 2)
        nl, fl = self.transformer
        p_ac = np.where(p_ac > 0, p_ac - nl * pn - fl * pn * (p_ac / pn) ** 2, 0.0)
        p_ac = np.maximum(p_ac, 0.0)
        p_grid = p_ac * (1.0 - self.availability)

        # loss tree -----------------------------------------------------------------------------
        nom = lambda g: e(g) / 1000.0 * kwp                                                    # noqa: E731
        tree = []

        def step(label, value, kind="loss"):
            tree.append([label, float(value), kind])

        step("Global horizontal irradiation", nom(ghi), "ref")
        step("Transposition to the array plane", nom(poa0))
        step("Horizon shading", nom(beam1 + sky1 + ground1))
        if self.gcr is not None and self.tracking == "fixed":
            step("Row-to-row shading", nom(beam2 + sky2 + ground1))
        step("Incidence angle (IAM)", nom(beam3 + sky3 + ground3))
        step("Soiling and snow", nom(front))
        if bif > 0:
            step("Bifacial rear-side gain", nom(g_tot))
        step("PV efficiency at low light", e(p_irr))
        step("PV temperature", e(p_temp))
        step("Light-induced degradation", e(p1))
        step("Module quality", e(p2))
        step("Mismatch", e(p3))
        step("DC ohmic wiring", e(p_dc))
        step("Inverter efficiency", e(unclipped))
        step("Inverter clipping (AC limit)", e(p_ac_inv))
        step("AC wiring and transformer", e(p_ac))
        step("Availability", e(p_grid))
        rows, prev = [], None
        for label, val, kind in tree:
            if kind == "ref":
                rows.append((label, val, None, None))
            else:
                rows.append((label, val, None if prev is None else val - prev, None if not prev else (val / prev - 1.0)))
            prev = val
        month_e = np.array([float(p_grid[MONTH == m].sum()) for m in range(12)])
        e_grid = float(p_grid.sum())
        poa_kwh = float(poa0.sum() / 1000.0)
        clip = e(unclipped) - e(p_ac_inv)
        sel = up & (poa0 > 50)
        optical = float(np.mean(1 - front[sel] / poa0[sel])) if np.any(sel) else 0.0
        return PlantResult(self, w, rows, month_e, e_grid, e_grid / kwp, e_grid / (kwp * poa_kwh) if poa_kwh > 0 else 0.0,
                           e_grid / (self.ac_kw * 8760.0), clip, float(p_grid.max()), poa_kwh, float(ghi.sum() / 1000.0),
                           {"p_grid": p_grid, "p_dc": p_dc, "poa": front, "g_tot": g_tot, "tcell": tcell, "p_ac": p_ac},
                           optical)

    def run_years(self, weathers):
        """Run several weather years: the list of results and the relative standard deviation of the annual energy."""
        res = [self.run(w) for w in weathers]
        e = np.array([r.annual_kwh for r in res])
        return res, float(e.std(ddof=1) / e.mean()) if len(e) > 1 else None


DEFAULT_SIGMA = {"interannual variability": 0.035, "irradiation data": 0.04, "PV model": 0.03, "plant and degradation": 0.015}
Z = {50: 0.0, 75: 0.6745, 90: 1.2816, 95: 1.6449, 99: 2.3263}


@dataclass
class PlantResult:
    plant: PVPlant
    weather: Weather
    tree: list                           # (label, energy kWh, step change kWh, step change fraction)
    monthly_kwh: np.ndarray
    annual_kwh: float
    specific_yield: float                # kWh/kWp
    performance_ratio: float             # energy / (kWp x in-plane irradiation without shading or optical losses)
    capacity_factor: float               # of the AC rating
    clipped_kwh: float
    peak_kw: float
    poa_kwh_m2: float
    ghi_kwh_m2: float
    hourly: dict
    mean_optical_loss: float = 0.0
    sigma: dict = field(default_factory=lambda: dict(DEFAULT_SIGMA))

    def p_values(self, sigma=None):
        """Annual energy exceeded with 50, 75, 90, 95 and 99 % probability (normal distribution of the combined uncertainty)."""
        s = math.sqrt(sum(v * v for v in (sigma or self.sigma).values()))
        return {p: self.annual_kwh * (1.0 - z * s) for p, z in Z.items()}, s

    def lifetime_kwh(self, years=25):
        """Annual energy by year: the first year includes the LID already in the tree, then yearly degradation."""
        d = self.plant.module.degradation
        return [self.annual_kwh * (1.0 - d) ** y for y in range(years)]

    def to_text(self, tree=True):
        p = self.plant
        ratio = p.dc_ac_ratio
        out = [f"{p.name}: {p.kwp:,.1f} kWp ({p.n_modules} x {p.module.name}), {p.ac_kw:,.0f} kW AC ({p.n_inverters} x {p.inverter.name}), "
               f"DC/AC {ratio:.2f}",
               f"site {self.weather.name} ({self.weather.source}); " +
               (f"fixed tilt {p.tilt:g}, azimuth {p.azimuth:g}" if p.tracking == "fixed" else "single-axis tracker") +
               (f", gcr {p.gcr:.2f}" if p.gcr else ""),
               f"{'':<6}" + "".join(f"{m:>8}" for m in MONTH_NAMES), f"{'kWh':<6}" + "".join(f"{v:>8.0f}" for v in self.monthly_kwh),
               f"annual {self.annual_kwh:,.0f} kWh = {self.specific_yield:,.0f} kWh/kWp, performance ratio {self.performance_ratio:.3f}, "
               f"capacity factor {100 * self.capacity_factor:.1f} %, peak {self.peak_kw:,.1f} kW; global horizontal "
               f"{self.ghi_kwh_m2:,.0f} kWh/m2, in the array plane {self.poa_kwh_m2:,.0f} kWh/m2"]
        if tree:
            out.append(f"\n{'loss tree':<36}{'energy (kWh)':>14}{'step (kWh)':>14}{'step (%)':>10}")
            for label, val, dv, fr in self.tree:
                out.append(f"{label:<36}{val:>14,.0f}" + ("" if dv is None else f"{dv:>+14,.0f}{100 * fr:>+9.2f}%"))
            tot = self.annual_kwh / self.tree[0][1] - 1.0
            out.append(f"{'energy to the grid against horizontal reference':<36}{self.annual_kwh:>14,.0f}{'':>14}{100 * tot:>+9.1f}%")
        pv, s = self.p_values()
        out.append(f"\nuncertainty {100 * s:.1f} % (" + ", ".join(f"{k} {100 * v:.1f} %" for k, v in self.sigma.items()) + ")")
        out.append("P50 {0:,.0f}   P75 {1:,.0f}   P90 {2:,.0f}   P95 {3:,.0f}   P99 {4:,.0f}  kWh/year".format(*[pv[k] for k in (50, 75, 90, 95, 99)]))
        return "\n".join(out)

    # ---- plots and report
    def plot_tree(self, ax=None, save=None):
        from ..core.plotstyle import CURVES, style
        import matplotlib
        matplotlib.use("Agg", force=False)
        import matplotlib.pyplot as plt
        rows = self.tree[1:]
        with style():
            fig, ax = plt.subplots(figsize=(9, 5.2)) if ax is None else (ax.figure, ax)
            labels = [r[0] for r in rows]
            ref = self.tree[0][1]
            vals = [r[1] / ref * 100 for r in rows]
            prev = 100.0
            for i, (lab, v) in enumerate(zip(labels, vals)):
                col = CURVES[2] if v >= prev else CURVES[1]
                ax.barh(i, v - prev, left=prev, color=col, height=0.7)
                ax.text(max(v, prev) + 0.6, i, f"{v - prev:+.1f} %", va="center", fontsize=8)
                prev = v
            ax.set_yticks(range(len(labels)), labels, fontsize=8)
            ax.invert_yaxis()
            ax.axvline(100, color="#6b7280", lw=0.8)
            lo = min(vals + [100]) - 8
            ax.set_xlim(lo, max(vals + [100]) + 8)
            ax.set_xlabel("energy relative to the horizontal irradiation at STC efficiency (%)")
            ax.set_title(f"Loss tree: {self.annual_kwh:,.0f} kWh a year, PR {self.performance_ratio:.2f}")
            ax.grid(axis="y", visible=False)
            fig.tight_layout()
            if save:
                fig.savefig(save, dpi=140)
        return fig

    def plot_monthly(self, save=None):
        from ..core.plotstyle import CURVES, style
        import matplotlib
        matplotlib.use("Agg", force=False)
        import matplotlib.pyplot as plt
        with style():
            fig, ax = plt.subplots(figsize=(9, 3.8))
            ax.bar(MONTH_NAMES, self.monthly_kwh, color=CURVES[0])
            ax.set_ylabel("energy to the grid (kWh)")
            ax.grid(axis="x", visible=False)
            fig.tight_layout()
            if save:
                fig.savefig(save, dpi=140)
        return fig

    def to_html(self, path):
        """One-page report: plant data, monthly energy, loss tree table and chart, uncertainty and P-values."""
        import matplotlib.pyplot as plt
        imgs = []
        for fig in (self.plot_monthly(), self.plot_tree()):
            buf = io.BytesIO()
            fig.savefig(buf, format="png", dpi=110)
            plt.close(fig)
            imgs.append(base64.b64encode(buf.getvalue()).decode())
        p = self.plant
        pv, s = self.p_values()
        trs = "".join(f"<tr><td>{l}</td><td class=n>{v:,.0f}</td><td class=n>{'' if d is None else f'{d:+,.0f}'}</td>"
                      f"<td class=n>{'' if f is None else f'{100 * f:+.2f} %'}</td></tr>" for l, v, d, f in self.tree)
        mon = "".join(f"<tr><td>{m}</td><td class=n>{v:,.0f}</td></tr>" for m, v in zip(MONTH_NAMES, self.monthly_kwh))
        html = f"""<!doctype html><meta charset=utf-8><title>{p.name} energy yield report</title>
<style>body{{font:14px system-ui,sans-serif;max-width:860px;margin:24px auto;color:#1f2937;padding:0 12px}}h1{{font-size:22px}}h2{{font-size:16px;margin-top:26px}}
table{{border-collapse:collapse;width:100%}}td,th{{padding:4px 8px;border-bottom:1px solid #e5e7eb;text-align:left}}td.n,th.n{{text-align:right;font-variant-numeric:tabular-nums}}
.k{{display:flex;gap:12px;flex-wrap:wrap}}.k div{{background:#f3f4f6;border-radius:8px;padding:10px 14px}}.k b{{display:block;font-size:20px}}img{{max-width:100%}}</style>
<h1>{p.name}: energy yield report</h1>
<p>{p.kwp:,.1f} kWp ({p.n_modules} x {p.module.name}), {p.ac_kw:,.0f} kW AC ({p.n_inverters} x {p.inverter.name}); site {self.weather.name}
({self.weather.source}).</p>
<div class=k><div>Annual energy (P50)<b>{self.annual_kwh:,.0f} kWh</b></div><div>Specific yield<b>{self.specific_yield:,.0f} kWh/kWp</b></div>
<div>Performance ratio<b>{self.performance_ratio:.3f}</b></div><div>P90<b>{pv[90]:,.0f} kWh</b></div><div>Capacity factor<b>{100 * self.capacity_factor:.1f} %</b></div></div>
<h2>Monthly energy</h2><img src="data:image/png;base64,{imgs[0]}"><h2>Loss tree</h2><img src="data:image/png;base64,{imgs[1]}">
<table><tr><th>Step</th><th class=n>Energy (kWh)</th><th class=n>Change (kWh)</th><th class=n>Change</th></tr>{trs}</table>
<h2>Uncertainty and exceedance probabilities</h2><p>Combined standard deviation {100 * s:.1f} % ({', '.join(f'{k} {100 * v:.1f} %' for k, v in self.sigma.items())}).</p>
<table><tr><th>Probability of exceedance</th><th class=n>Annual energy (kWh)</th><th class=n>kWh/kWp</th></tr>
{''.join(f"<tr><td>P{k}</td><td class=n>{v:,.0f}</td><td class=n>{v / p.kwp:,.0f}</td></tr>" for k, v in pv.items())}</table>
<h2>Month by month</h2><table><tr><th>Month</th><th class=n>kWh</th></tr>{mon}</table>
<p style="color:#6b7280;font-size:12px">Generated by OpenPE. Single-diode module model, hourly simulation; see the documentation for the models and their limits.</p>"""
        with open(path, "w", encoding="utf-8") as fh:
            fh.write(html)
        return path
