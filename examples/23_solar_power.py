"""Solar power simulation.

  1. the module: a single-diode model fitted to datasheet values, I-V and P-V curves for several irradiances, the power
     peaks of a partly shaded string
  2. the resource: sun position, clear-sky and cloudy days, the plane-of-array irradiance and the cell temperature
  3. the system: daily energy, the annual yield by month, the best tilt, a single-axis tracker
  4. the circuit: a PV array behind a boost converter whose duty ratio is set by a perturb-and-observe MPPT, followed through
     an irradiance drop (circuits/pv_boost_mppt.net)

Command line equivalents:  python -m openpe solar --curves,  python -m openpe solar --lat 48 --kwp 10 --annual,
python -m openpe run circuits/pv_boost_mppt.net.
"""
import os

import matplotlib
import numpy as np
from _common import out

from openpe import netlist, plotstyle, solar
from openpe.pv import PVModule

matplotlib.use("Agg")
ROOT = os.path.join(os.path.dirname(__file__), "..")

# 1. the module
module = PVModule.from_datasheet(voc=37.8, isc=8.9, vmp=30.5, imp=8.2, cells=60)
vmp, imp, pmp = module.mpp(1000, 25)
print(f"module: Pmp {pmp:.1f} W at {vmp:.2f} V; at 600 W/m2 {module.mpp(600, 25)[2]:.1f} W; at 65 degC {module.mpp(1000, 65)[2]:.1f} W")
shaded = [1000.0] * 11 + [300.0]                                   # a string of four modules, one substring shaded
v, i, p, peaks = module.string_mpp(shaded)
print(f"partly shaded string of 4: global maximum {p:.0f} W at {v:.0f} V, power peaks at " + ", ".join(f"{pv:.0f} W ({vv:.0f} V)" for vv, pv in peaks))
solar.plot_curves(module, save=out("23_pv_curves.png"), shaded=[1000.0] * 2 + [300.0])

# 2-3. resource and system
site = solar.PVSystem(kwp=10, lat=48.1, lon=11.6, tz=1, tilt=35)
for name, sky in (("clear", 1.0), ("partly cloudy", 0.6), ("overcast", 0.25)):
    print(f"21 June, {name}: " + site.day(172, 10, sky).to_text())
solar.plot_day(site.day(172, 10, 0.7, seed=4), save=out("23_solar_day.png"))
year = site.year("temperate")
print(year.to_text())
solar.plot_year(year, save=out("23_solar_year.png"))
best, _, table = solar.optimize_tilt(site, climate="temperate")
print(f"best fixed tilt {best:g} degrees: {max(r[2] for r in table):.0f} kWh/kWp (flat: {table[0][2]:.0f}, vertical: {table[-1][2]:.0f})")
track = solar._variant(site, tracking="single_axis").year("sunny").specific_yield
fixed = site.year("sunny").specific_yield
print(f"sunny climate: single-axis tracker {track:.0f} kWh/kWp against fixed {fixed:.0f} ({100 * (track / fixed - 1):.0f} % more)")

# 4. the circuit
nl = netlist.load(os.path.join(ROOT, "circuits", "pv_boost_mppt.net"))
res = nl.run()
res = res if hasattr(res, "data") else res[0]
ppv, n = res.data["ppv"], len(res.data["ppv"])
arr = module.scaled(2, 1)
for label, a, b, g in (("1000 W/m2", 0.08, 0.13, 1000), ("600 W/m2", 0.23, 0.26, 600)):
    k0, k1 = int(a / 0.26 * (n - 1)), int(b / 0.26 * (n - 1))
    print(f"MPPT at {label}: {ppv[k0:k1].mean():.0f} W of {arr.mpp(g, 25)[2]:.0f} W available")
with plotstyle.style():
    import matplotlib.pyplot as plt
    t = np.linspace(0, 0.26, n)
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(9, 5.5), sharex=True)
    a1.plot(t * 1e3, ppv, label="PV power")
    a1.step([0, 130, 260], [arr.mpp(1000, 25)[2]] * 2 + [arr.mpp(600, 25)[2]], where="post", color="#6b7280", ls="--", label="maximum available")
    a1.set_ylabel("W")
    a1.legend()
    a2.plot(t * 1e3, res.data["duty"], color="#d97706")
    a2.set_ylabel("duty ratio")
    a2.set_xlabel("time (ms)")
    fig.tight_layout()
    fig.savefig(out("23_mppt.png"), dpi=140)
print("figures written to examples/output/")
