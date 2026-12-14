"""Distributed EV battery-charging station: from the converter to the distribution module.

Four levels of the same simulator:

  1. the battery  - a 75 kWh pack's real charge curve (CC-CV with the taper above 80 %, heating)
  2. the charger  - circuits/ev_dc_fast_charger.net: an 800 V bus, a buck converter and its control loops charging a
                    lithium-ion pack (the circuit-level `Y` element) in constant current, then constant voltage
  3. the station  - evstations/downtown_hub.evs: two clusters on one transformer, fast and AC chargers, a stationary
                    battery and solar, a day of vehicles under a smart-charging policy
  4. the distribution module - the same station as a power system: voltage through the day, fault levels, feeder and
                    breaker checks, arc flash, harmonics, a one-line diagram and the bill of materials

and the smart-charging policies compared on a van depot (`python -m openpe ev evstations/depot_overnight.evs --compare`).
"""
import os

import matplotlib
from _common import out

import openpe as pe
import openpe.ev as ev

matplotlib.use("Agg")

ROOT = os.path.join(os.path.dirname(__file__), "..")

# 1. battery charge curve
ev.plot_charge_curve(ev.BatteryPack(75, 96, soc=0.1, c_rate=1.8), save=out("20_charge_curve.png"))
print("10 -> 80 % of a 75 kWh pack:", f"{60 * ev.BatteryPack(75, 96, 0.1, 1.8).time_to_reach(0.8):.1f} min at its own limit")

# 2. converter-level charger
res = pe.load_netlist(os.path.join(ROOT, "circuits", "ev_dc_fast_charger.net")).run()
res.plot("V(bat)", "I(L1)", "soc(Y1)", save=out("20_dc_charger.png"), title="DC fast charger: constant current, then constant voltage")
print(f"charger: SOC {res['soc(Y1)'][0]:.2f} -> {res['soc(Y1)'][-1]:.2f}, final pack voltage {res['V(bat)'][-1]:.1f} V")

# 3 + 4. the station and its distribution module
case = ev.load_evs(os.path.join(ROOT, "evstations", "downtown_hub.evs"))
text, o = ev.run_evs(case)
print(text)
ev.plot_dashboard(o["result"], save=out("20_station_dashboard.png"))
ev.plot_one_line(o["result"], save=out("20_station_one_line.png"))

# smart-charging policies on a depot
depot = ev.load_evs(os.path.join(ROOT, "evstations", "depot_overnight.evs"))
rows, table = ev.compare_policies(depot)
print(table)
print("plots written to", os.path.dirname(out("x")))
