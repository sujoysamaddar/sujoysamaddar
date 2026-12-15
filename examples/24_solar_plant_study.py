"""A complete solar plant study, the way a design tool does it.

  1. weather: an hourly typical year (a real EPW / PVGIS file is read the same way: weather.read_epw, weather.read_csv)
  2. design: string length against the inverter's voltage window, DC/AC ratio, row pitch, cables and a bill of materials
  3. yield: hourly simulation with shading, incidence angle, soiling, bifacial gain, temperature, inverter and wiring losses; the loss tree and
     the P50 / P90 energy
  4. alternatives: tilt, row spacing, module orientation, bifacial modules and a tracker
  5. economics: self-consumption, a battery, LCOE, NPV, IRR and payback
  6. grid: how much PV the connection point can take (hosting capacity)

The same study from the command line:  python -m openpe pv --kwp 500 --lat 48.1 --lon 11.6 --finance --report report.html
"""
import os

import tempfile

from _common import out

from openpe import pvdb, solarfin, solarlayout, weather
from openpe.plant import PVPlant
from openpe.power import PowerSystem
from openpe.power.pvstudy import hosting_capacity

# 1. weather (write and re-read an EPW file to show the reader)
wx = weather.synthetic(lat=48.1, lon=11.6, tz=1, climate="temperate", seed=1, name="Munich-like")
with tempfile.TemporaryDirectory() as tmp:
    weather.write_epw(wx, os.path.join(tmp, "site.epw"))
    wx = weather.read_epw(os.path.join(tmp, "site.epw"))
print(wx.summary())

# 2. design
module, inverter = pvdb.module("550 W mono"), pvdb.inverter("100 kW")
design = solarlayout.design_array(module, inverter, kwp_target=500, dc_ac=1.2, t_min=-15, lat=wx.lat, tilt=25)
print("\n" + design.to_text())

# 3. yield and loss tree
plant = design.plant(azimuth=180, layout="landscape", name="Factory roof and carport")
res = plant.run(wx)
print("\n" + res.to_text())
res.plot_tree(save=out("24_loss_tree.png"))
res.plot_monthly(save=out("24_monthly.png"))
res.to_html(out("24_report.html"))

# 4. alternatives
print("\nalternatives (kWh/kWp):")
for label, kw in (("tilt 15", dict(tilt=15)), ("tilt 25 (design)", {}), ("tilt 40", dict(tilt=40)), ("east-west 10, close rows", dict(tilt=10, azimuth=90, gcr=0.8)),
                  ("portrait modules", dict(layout="portrait")), ("single-axis tracker", dict(tracking="single_axis")),
                  ("horizon 15 degrees to the south", dict(horizon=[(90, 4), (180, 15), (270, 4)]))):
    r = design.plant(**{"azimuth": 180, **kw}).run(wx)
    print(f"  {label:<34}{r.specific_yield:>7.0f}   PR {r.performance_ratio:.3f}")
bif = PVPlant(pvdb.module("550 W bifacial"), inverter, design.n_series, design.n_strings, design.n_inverters, tilt=25, gcr=design.gcr).run(wx)
print(f"  {'bifacial modules, albedo 0.2':<34}{bif.specific_yield:>7.0f}   PR {bif.performance_ratio:.3f}")
years = weather.synthetic_years(5, lat=48.1, lon=11.6, tz=1, climate="temperate", seed=7)
_, sd = plant.run_years(years)
print(f"  five other weather years: standard deviation of the annual energy {100 * sd:.1f} %")

# 5. economics
load = solarfin.load_profile("commercial", annual_kwh=1.1 * res.annual_kwh)
capex = solarfin.Capex(per_kwp=820, kwp=plant.kwp, inverter_per_kw=55, ac_kw=plant.ac_kw)
tariff = solarfin.Tariff(import_price=0.26, export_price=0.07, demand_per_kw_month=6.0)
print("\neconomics")
for label, bat in (("no battery", None), ("200 kWh / 100 kW battery", solarfin.BatterySpec(kwh=200, kw=100))):
    f = solarfin.analyze(res.hourly["p_grid"], load, capex, tariff, bat, degradation=module.degradation, discount=0.06)
    print(f"  {label}: investment {f.capex:,.0f}, self-consumption {100 * f.self_consumption:.0f} %, LCOE {f.lcoe:.3f}, NPV {f.npv:,.0f}, "
          f"IRR {100 * f.irr:.1f} %, payback {f.payback:.1f} years")
    if bat is None:
        solarfin.plot_cashflow(f, save=out("24_cashflow.png"))

# 6. grid connection
ps = PowerSystem("site", base_mva=10, freq=50)
ps.add_bus("GRID", kv=11)
ps.add_bus("MV", kv=11)
ps.add_bus("LV", kv=0.4)
ps.add_utility("U1", "GRID", mva_sc=150, xr=7)
ps.add_line("FEEDER", "GRID", "MV", r=0.6, x=0.8, unit="ohm")
ps.add_transformer("T1", "MV", "LV", mva=1.6, z_pct=6, xr=7)
ps.add_load("FACTORY", "LV", mw=0.35, mvar=0.1)
hc = hosting_capacity(ps, "LV", step_mw=0.1, allow_reverse=True)
print(f"\ngrid: the 400 V bus takes {hc.limit_mw:.1f} MW of PV before {hc.limiting}; the plant peaks at {res.peak_kw / 1000:.2f} MW AC")
print("figures and report written to examples/output/")
