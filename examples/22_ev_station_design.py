"""EV charging-station design and planning.

From a brief (demand, service targets, site limits) to a costed design and a growth plan:

  1. queueing: how many outlets does the busiest hour call for? (Erlang-B, with the charging time taken from the battery model)
  2. design: the sized station is simulated for a day with several random vehicle sequences and improved until the service
     targets hold, then trimmed of the outlets the queueing estimate over-provided
  3. cost: capital cost by item, running cost and the day's energy economics
  4. alternatives: a sweep of the number of fast outlets, and storage or solar added
  5. plan: ten years of demand growth - add capacity when the targets need it, or build for the final year at once

The brief is evstations/design_retail_park.evs (`python -m openpe ev evstations/design_retail_park.evs --plot plan.png`).
"""
import os

import matplotlib
from _common import out

import openpe.ev as ev

matplotlib.use("Agg")

ROOT = os.path.join(os.path.dirname(__file__), "..")
case = ev.load_evs(os.path.join(ROOT, "evstations", "design_retail_park.evs"))
brief = ev.brief_from_case(case)

# 1. queueing
lam = brief.vehicles_per_day * ev.peak_hour_fraction(brief.shape)
t_dc = {t: ev.fast_session_hours(brief, t) * 60 for t in ("DC50", "DC150", "DC350")}
print(f"busiest hour: {lam:.1f} vehicles; minutes on a fast outlet: " + ", ".join(f"{t} {m:.0f}" for t, m in t_dc.items()))
start = ev.analytic_start(brief)
print(f"queueing estimate (2 % blocking): {start.n_dc} x {start.dc_type} + {start.n_ac} x {start.ac_type}")

# 2 + 3. the design
design = ev.design_station(brief)
print()
print(design.to_text())

# 4. alternatives
print("\nFast outlets around the chosen number:")
rows = ev.sweep(brief, design.spec, "n_dc", [max(1, design.spec.n_dc + d) for d in range(-2, 3)])
print(ev.sweep_text(rows, "DC outlets"))
print("\nWith storage or solar added:")
opts = ev.compare_options(brief, {"as designed": {"n_dc": design.spec.n_dc, "n_ac": design.spec.n_ac, "dc_type": design.spec.dc_type},
                                  "+ 200 kWh storage": {"n_dc": design.spec.n_dc, "n_ac": design.spec.n_ac, "ess_kwh": 200.0, "ess_kw": 100.0},
                                  "+ 80 kWp solar": {"n_dc": design.spec.n_dc, "n_ac": design.spec.n_ac, "pv_kwp": 80.0}})
for o in opts:
    pb = "n/a" if o["payback"] is None else f"{o['payback']:.1f} y"
    print(f"  {o['option']:<20} capex {o['capex']:>10,.0f}  margin/yr {o['margin/yr']:>9,.0f}  payback {pb:>7}  lost {o['lost %']:.1f} %  peak {o['peak kW']:.0f} kW")

# 5. the growth plan
plan = ev.plan_expansion(brief, design, years=10, growth=0.10)
print()
print(plan.to_text())
ev.plot_design(design, plan, rows, save=out("22_design_plan.png"))

# the designed station as an ordinary .evs file, ready to hand-tune and simulate
with open(out("22_designed_station.evs"), "w", encoding="utf-8") as fh:
    fh.write(design.to_evs())
print("\nplots and the designed station written to", os.path.dirname(out("x")))
