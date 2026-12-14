"""Generator circuit simulation: synchronous, permanent-magnet and DC generators as circuit elements.

  1. open-circuit characteristic and load regulation of a synchronous generator (against the closed-form phasor result)
  2. AVR and governor: a load step on a 20 kW set - the voltage regulator restores the terminal voltage, the droop governor
     lets the frequency fall
  3. a sudden three-phase short circuit: DC offset, then the steady fault current E / sqrt(Ra^2 + Xs^2)
  4. a generator on a stiff network: the rotor swings at the electromechanical frequency after a torque step
  5. a permanent-magnet wind generator behind a diode rectifier and a DC link
  6. a self-excited shunt DC generator building up from its residual flux

Shows: the W and N elements, field excitation from a controlled source, control blocks reading speed(W1), `.change`.
"""
import math
import os

import matplotlib
import numpy as np
from _common import out

import openpe as pe

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

CIRCUITS = os.path.join(os.path.dirname(__file__), "..", "circuits")


def load(name):
    return pe.load_netlist(os.path.join(CIRCUITS, name))


# 1. open-circuit characteristic and load regulation (constant speed: a very large inertia)
def bench(if_field, rload=None, isat=None):
    load_lines = "" if rload is None else "".join(f"R{k} {p} 0 {rload}\n" for k, p in enumerate("abc", 1))
    return pe.parse_netlist(f"""* bench
W1 a b c 0 f1 f2 vll=400 f=50 p=2 xs=1.2 ra=0.1 j=1e5 if=2 rf=10 lf=0.1 if0={if_field} {'isat=%g' % isat if isat else ''}
Vf f1 f2 DC {10 * if_field}
Rg a 0 1meg
{load_lines}.tran 100u 0.3
.plot V(a)
.end""").run().last(0.06).rms("V(a)") * math.sqrt(3)


ifs = np.linspace(0.2, 4.0, 12)
occ_lin = [bench(i) for i in ifs]
occ_sat = [bench(i, isat=2.5) for i in ifs]
loads = np.array([1e6, 40, 20, 12, 8, 6])
reg = [bench(2.0, r) for r in loads]
e_ll = 400.0
analytic = [e_ll * r / math.hypot(r + 0.1, 1.2) for r in loads]
print("load regulation (line voltage, V):")
for r, v, a in zip(loads, reg, analytic):
    print(f"  {r:9.0f} ohm/phase: simulated {v:7.2f}, phasor calculation {a:7.2f}")
fig, ax = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
ax[0].plot(ifs, occ_lin, "o-", label="linear field")
ax[0].plot(ifs, occ_sat, "s-", label="saturating field (isat 2.5 A)")
ax[0].set(xlabel="field current (A)", ylabel="no-load line voltage (V)", title="Open-circuit characteristic")
ax[0].legend()
ax[1].plot(range(len(loads)), reg, "o-", label="simulated")
ax[1].plot(range(len(loads)), analytic, "x--", label="phasor calculation")
ax[1].set_xticks(range(len(loads)), ["open", "40", "20", "12", "8", "6"])
ax[1].set(xlabel="load resistance per phase (ohm)", ylabel="line voltage (V)", title="Load regulation, constant field")
ax[1].legend()
fig.savefig(out("21_characteristics.png"), dpi=130)

# 2. AVR and governor
r = load("synchronous_generator_avr.net").run()
r.plot("vrms", "freq(W1)", "Ia(W1)", "If(W1)", save=out("21_avr_governor.png"), title="Load step at 2 s: AVR holds the voltage, the governor droops")
t = r.t
for a, b, label in ((1.5, 1.99, "before the step"), (4.5, 5.0, "after the step ")):
    m = (t > a) & (t < b)
    print(f"{label}: terminal {r['vrms'][m].mean():6.1f} V, frequency {r['freq(W1)'][m].mean():6.2f} Hz, field {r['If(W1)'][m].mean():4.2f} A")

# 3. short circuit
r = load("generator_short_circuit.net").run()
r.plot("Ia(W1)", "Ib(W1)", save=out("21_short_circuit.png"), title="Sudden three-phase short circuit at 0.3 s")
t, ia = r.t, r["Ia(W1)"]
print(f"short circuit: first peak {np.abs(ia[(t > 0.3) & (t < 0.34)]).max():.0f} A; steady {np.sqrt(np.mean(ia[-2000:] ** 2)):.1f} A rms "
      f"(E / Z = {230.94 / math.hypot(0.1, 1.2):.1f} A)")

# 4. generator on a stiff network
r = load("generator_on_grid.net").run()
r.plot("speed(W1)", "Pe(W1)", save=out("21_on_grid.png"), title="Torque step at 0.5 s: the rotor swings and settles")

# 5. PM wind generator
r = load("pmsg_wind_rectifier.net").run()
r.plot("V(dcp,dcn)", "speed(W1)", "Ia(W1)", save=out("21_wind_pmsg.png"), title="Wind gust at 1 s: PM generator, rectifier and DC link")

# 6. shunt DC generator
r = load("dc_generator_shunt.net").run()
r.plot("V(a)", "If(N1)", "I(N1)", save=out("21_dc_shunt.png"), title="Self-excited DC generator: build-up, then a load at 1.5 s")
print("plots written to", os.path.dirname(out("x")))
