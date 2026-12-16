"""Optoelectronics: LED and laser, photodiode and solar cell, optocoupler, optical links, LED lighting.

  1. the LED as a circuit element: forward voltage, light output, efficiency droop and temperature (O in a netlist), and its self-heating
  2. a laser diode's L-I curve with its threshold
  3. a photodiode as a detector (reverse biased) and as a solar cell (I-V curve under light)
  4. an optocoupler: current transfer ratio against LED current and the bandwidth-limited pulse response
  5. an optical data link in one simulation: IR LED -> 1 % coupling -> photodiode -> transimpedance amplifier -> comparator
  6. LED lighting: a constant-current buck driver, PWM dimming and its flicker (IEEE 1789), the illuminance of a luminaire array
  7. a fibre link budget and the receiver sensitivity for a bit-error rate

Command line:  python -m openpe optics led|string|driver|flicker|lighting|link|receiver  (see --help);  netlist letters O, Z and A.
"""
import os

import matplotlib
import numpy as np
from _common import out

from openpe import netlist, optics as ox, plotstyle

matplotlib.use("Agg")
ROOT = os.path.join(os.path.dirname(__file__), "..")


def run(text):
    r = netlist.parse(text).run()
    return r if hasattr(r, "data") else r[0]


# 1. LED operating points and self-heating
print("LED operating points at 20 mA (junction 25 degC):")
for color in ("red", "amber", "green", "blue", "white", "ir940"):
    p = ox.led_point(color, 20e-3)
    print(f"  {color:<6} {p['wl']:>5.0f} nm  Vf {p['vf']:.2f} V  {p['p_opt'] * 1e3:5.1f} mW optical  {p['lumen']:5.2f} lm  {p['wallplug'] * 100:4.1f} % wall-plug")
ox.plot_led_curves("white", save=out("25_led_curves.png"))
r = run("V1 a 0 DC 12\nR1 a b 24\nO1 b 0 color=white if=350m vf=3.05 eqe=0.55 droop=1.5 rth=15 cth=1m\n.tran 20u 40m\n")
print(f"white power LED on 12 V with 24 ohm: {r.data['I(O1)'][-1] * 1e3:.0f} mA, junction {r.data['tj(O1)'][0]:.0f} -> {r.data['tj(O1)'][-1]:.0f} degC, "
      f"light {r.data['lumen(O1)'][5]:.0f} -> {r.data['lumen(O1)'][-1]:.0f} lm")

# 2. laser L-I
cur = np.linspace(0, 80e-3, 41)
pw = []
for i in cur:
    pw.append(netlist.parse(f"I1 0 b DC {i}\nO1 b 0 color=laser ith=20m eta_s=0.6\n.op\n").op().probes["popt(O1)"])
print(f"laser: threshold 20 mA, {pw[-1] * 1e3:.0f} mW at 80 mA (slope {(pw[-1] - pw[20]) / (cur[-1] - cur[20]):.2f} W/A)")

# 3. photodiode: solar-cell I-V under 1 mW
res = netlist.parse("V1 a 0 0\nZ1 a 0 light=1m wl=850\n.dc V1 0 0.65 0.01\n").dc()
v, i = np.array(res.data["V(a)"]), -np.array(res.data["I(Z1)"])
k = int(np.argmax(v * i))
print(f"photodiode as a solar cell at 1 mW: Isc {i[0] * 1e3:.3f} mA ({i[0] / 1e-3:.3f} A/W), Voc {v[np.argmin(np.abs(i))]:.2f} V, maximum power {v[k] * i[k] * 1e3:.3f} mW at {v[k]:.2f} V")

# 4. optocoupler: CTR against LED current, pulse response
ctr = []
curr = np.logspace(-4, -1.3, 25)
for i_f in curr:
    o = netlist.parse(f"V1 a 0 DC 5\nR1 a k {(5 - 1.2) / i_f:.3f}\nA1 k 0 c e ctr=1.0 if=5m\nV2 vcc 0 DC 10\nR2 vcc c 100\nR3 e 0 1m\n.op\n").op()
    ctr.append(o.probes["Ic(A1)"] / o.probes["I(A1)"])
print(f"optocoupler CTR: {ctr[0]:.2f} at 0.1 mA, {max(ctr):.2f} at its peak, {ctr[-1]:.2f} at 50 mA")
rp = run("V1 a 0 DC 0 SQUARE 0 5 1k 0.5\nR1 a k 760\nA1 k 0 c e ctr=1 if=5m bw=20k\nV2 vcc 0 DC 10\nR2 vcc c 100\nR3 e 0 1m\n.tran 0.2u 0.5m\n")

# 5. optical link
rl = run(open(os.path.join(ROOT, "circuits", "optical_link_tia.net")).read())
bits = np.mean(np.array(rl.data["gate"]) == np.array(rl.data["bits"]))
print(f"IR link (1 % coupling, 47 kohm TIA): {max(rl.data['V(tia)']):.2f} V swing, {100 * bits:.1f} % of samples decoded right")

with plotstyle.style():
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(2, 2, figsize=(11, 6.5))
    ax[0, 0].plot(cur * 1e3, np.array(pw) * 1e3)
    ax[0, 0].set(xlabel="current (mA)", ylabel="optical power (mW)", title="Laser diode L-I (threshold 20 mA)")
    ax[0, 1].plot(v, i * 1e3, label="current")
    ax[0, 1].plot(v, v * i * 1e3, label="power (mW)")
    ax[0, 1].set(xlabel="voltage (V)", ylabel="mA / mW", title="Photodiode as a solar cell (1 mW at 850 nm)")
    ax[0, 1].legend()
    ax[1, 0].semilogx(curr * 1e3, ctr)
    ax[1, 0].set(xlabel="LED current (mA)", ylabel="CTR", title="Optocoupler current transfer ratio")
    t = np.array(rl.t if hasattr(rl, "t") else rl.data["t"]) * 1e6
    ax[1, 1].plot(t, rl.data["gate"], label="sent", lw=1)
    ax[1, 1].plot(t, rl.data["V(tia)"], label="TIA output (V)", lw=1)
    ax[1, 1].plot(t, np.array(rl.data["bits"]) * 0.9 + 0.05, label="received", lw=1, ls="--")
    ax[1, 1].set(xlabel="time (us)", title="Optical link: LED -> photodiode -> TIA -> comparator")
    ax[1, 1].legend(loc="upper right", fontsize=7)
    fig.tight_layout()
    fig.savefig(out("25_optoelectronics.png"), dpi=140)

# 6. LED lighting
drv = ox.buck_led_driver(24, 3 * 3.05 * 1.0, 0.35, 200e3)
rb = run(open(os.path.join(ROOT, "circuits", "led_driver_buck.net")).read())
print(f"buck LED driver: duty {drv['duty']:.2f}, L {drv['L'] * 1e6:.0f} uH; simulated LED current {np.mean(rb.data['il'][-5000:]) * 1e3:.0f} mA, "
      f"{rb.data['lumen(O1)'][-1]:.0f} lm per LED, junction {rb.data['tj(O1)'][-1]:.0f} degC")
rd = run(open(os.path.join(ROOT, "circuits", "led_pwm_dimming.net")).read())
td = np.array(rd.t if hasattr(rd, "t") else rd.data["t"])
for f, duty in ((200, 0.3), (2000, 0.3)):
    rr = run(f"Vs a 0 DC 12\nR1 a b 150\nO1 b c color=white if=20m vf=3.0\nS1 c 0 gate\nB1 SQUARE gate freq={f} duty={duty} vmin=0 vmax=1\n.tran 5u 50m\n")
    tt = np.array(rr.t if hasattr(rr, "t") else rr.data["t"])
    m = ox.flicker_metrics(tt, rr.data["lumen(O1)"], (25e-3, 50e-3))
    print(f"  PWM dimming at {f} Hz, duty {duty}: average {m['mean']:.2f} lm, flicker {m['percent']:.0f} %, IEEE 1789: {m['ieee1789']}")
leds = ox.led_grid(4, 4, 1.5, 2.5, 800.0, 60.0)
m = ox.illuminance_map(leds, (-3.5, 3.5), (-3.5, 3.5), 71)
print(f"16 downlights of 800 lm at 2.5 m, 1.5 m pitch: average {m['avg']:.0f} lux, minimum/average {m['uniformity']:.2f}")
ox.plot_illuminance(m, save=out("25_illuminance.png"))

# 7. fibre link and receiver
rx = ox.Receiver(resp=0.85, rf=5e3, bw=0.7 * 1e9)
sens = ox.dbm(rx.sensitivity(1e-12))
lb = ox.LinkBudget(tx_dbm=-3.0, rx_sensitivity_dbm=sens, fibre_db_per_km=0.35, length_km=15.0, coupling_db=3.0, connectors=4, splices=6)
print(f"\n1 Gbit/s receiver sensitivity {sens:.1f} dBm at BER 1e-12;")
print(lb.to_text())
t3 = ox.tia_design(cin=1.0e-12 + 0.3e-12, rf=5e3, gbw=2e9)
print(f"TIA with 1.3 pF input and 5 kohm: bandwidth {t3['bandwidth'] / 1e6:.0f} MHz with a {t3['cf_opt'] * 1e15:.0f} fF feedback capacitor")
print("figures written to examples/output/")
