"""ETAP-style power-system studies on one industrial plant (openpe.power).

Loads powersystems/industrial_plant.psys and runs, in turn:
  load flow  -> short circuit  -> protection coordination + time-current plot
  -> arc flash at the 480 V switchgear  -> motor starting (static and dynamic)
  -> one-line diagram with results
and then the harmonic and stability cases.

Shows: PowerSystem / .psys files, load_flow, ShortCircuit, OvercurrentRelay, plot_tcc, arc_flash_study,
motor_start_dynamic, TransientStability, plot_sld.
"""
import os

import matplotlib
from _common import out

import openpe.power as P

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

PS = os.path.join(os.path.dirname(__file__), "..", "powersystems")
case = P.load_psys(os.path.join(PS, "industrial_plant.psys"))
ps = case.system

lf = P.load_flow(ps)
sc = P.ShortCircuit(ps)
print(lf.to_text(), "\n")
print(sc.report(), "\n")

# --- protection: feeder relay vs a downstream breaker, plotted against the 13.8 kV fault levels
relay = case.relays["FEEDER"]
breaker = P.ThermalMagneticBreaker("MV breaker 400 A", 400)
i_fault = sc.fault("MV", "3ph").i_ka * 1000 * 4.16 / 13.8                    # MV fault current seen at 13.8 kV
print(P.check_coordination(breaker, relay, 500, i_fault, cti=0.3), "\n")
P.plot_tcc([relay, breaker], faults={"MV fault (13.8 kV side)": i_fault}, save=out("18_tcc.png"))

# --- arc flash and motor starting
print(P.study_report(P.arc_flash_study(ps, {"LV": {"relay": None, "device": relay, "device_kv": 13.8}})), "\n")
dyn = P.motor_start_dynamic(ps, "M1")
print(dyn.to_text(), "\n")
fig, ax = plt.subplots(2, 1, figsize=(8, 6), sharex=True)
ax[0].plot(dyn.t, dyn.speed)
ax[0].set_ylabel("speed (pu)")
ax[1].plot(dyn.t, dyn.current_pu, label="current (pu)")
ax[1].plot(dyn.t, dyn.v_terminal, label="terminal voltage (pu)")
ax[1].set_xlabel("t (s)")
ax[1].legend()
fig.suptitle("Motor M1 direct-on-line start")
fig.savefig(out("18_motor_start.png"), dpi=120)

P.plot_sld(ps, lf, sc, save=out("18_one_line.png"), figsize=(12, 8))

# --- other studies from their own files
for name in ("vfd_harmonics.psys", "cogen_stability.psys"):
    c = P.load_psys(os.path.join(PS, name))
    text, _ = P.run_case(c)
    print(f"--- {name}\n{text}")
print("plots written to", os.path.dirname(out("x")))
