"""Power-converter design: from a specification to a loop-compensated, switching-level simulated converter.

  1. size ten topologies from the same kind of specification: duty, inductor and capacitor, stress, loss and efficiency estimates
  2. the averaged small-signal model of a boost converter (right-half-plane zero) checked against the switching simulation by injection
  3. compensator design on the model (PI, type 2, type 3, and the resonance-cancelling type 3c), loop gain and margins; the Bode figure
  4. closed-loop switching simulation of the generated netlist, with a load step
  5. magnetics: the inductor core, turns, gap, wire, losses and temperature rise; the saturating inductor line for the simulation
  6. LLC gain against frequency (first-harmonic approximation) and DAB power against phase shift
  7. a proportional-resonant controller tracking a 50 Hz reference

Command line:  python -m openpe converter boost --vin 12 --vout 24 --iout 2 --control auto --magnetics --bode loop.png --run
"""
import math

import matplotlib
import numpy as np
from _common import out

import openpe as pe
from openpe import converters as cv, magnetics as mg, netlist, plotstyle, smallsignal as ss

matplotlib.use("Agg")

# 1. ten topologies
print(f"{'topology':<10}{'specification':<26}{'duty':>7}  {'mode':<24}{'efficiency':>10}")
specs = {"buck": (24, 12, 5, 100e3), "boost": (12, 24, 2, 100e3), "buckboost": (12, 12, 2, 100e3), "sepic": (12, 24, 1, 100e3), "cuk": (12, 24, 1, 100e3),
         "flyback": (48, 12, 2, 100e3), "llc": (400, 48, 4, 100e3), "dab": (400, 400, 5, 50e3), "inverter": (400, 230, 5, 20e3), "inverter3": (700, 230, 10, 20e3)}
designs = {}
for name, args in specs.items():
    d = designs[name] = cv.design(name, *args, rc=0.02 if name in ("buck", "boost", "buckboost") else 0.0)
    e = d.efficiency(args[2])["efficiency"]
    print(f"{name:<10}{f'{args[0]:g} V -> {args[1]:g} V, {args[2]:g} A':<26}{d.duty:>7.3f}  {d.mode:<24}{100 * e:>9.1f} %")

# 2. boost: model against the switching simulation
boost = designs["boost"]
m = boost.model
print("\n" + m.to_text())
L, C, R = boost.parts["L"], boost.parts["C"], 24.0 / 2.0
freqs = np.array([200.0, 600.0, 1500.0])


def build():
    c = pe.Circuit("boost")
    c.V("Vin", "in", "0", 12.0)
    c.L("L1", "in", "sw", L, ic=4.0)
    c.S("Q1", "sw", "0", "g")
    c.D("D1", "sw", "out")
    c.C("C1", "out", "0", C, ic=24.0)
    c.R("RL", "out", "0", R)
    ideal = ss.averaged_model("boost", 12, 24, L, C, R)
    c.add(pe.Constant("ac_pert", 0.0), pe.Constant("D0", ideal.duty), pe.Sum("d", ["D0", "ac_pert"]), pe.PWM("g", "d", freq=100e3, carrier="sawtooth"), pe.VoltageSensor("vo", "out"))
    return c


resp = pe.ac_sweep(build, freqs, measure="vo", amplitude=0.01, dt=0.1e-6, t_settle=12e-3, cycles=3)
ideal = ss.averaged_model("boost", 12, 24, L, C, R).gvd.freq_response(freqs)
print("control-to-output gain, switching simulation against the averaged model:")
for f, a, b in zip(freqs, resp["mag_db"], ideal["mag_db"]):
    print(f"  {f:6.0f} Hz  simulated {a:6.2f} dB   model {b:6.2f} dB")

# 3. compensators
fmax = min(100e3 / 12, m.rhp_zero_hz / 5)
print(f"\ncompensators for the boost (crossover limit {fmax:.0f} Hz, right-half-plane zero at {m.rhp_zero_hz:.0f} Hz):")
for kind in ("pi", "type2", "type3"):
    for fc in (200.0, 600.0):
        try:
            c = ss.design_compensator(m.gvd, fc, 60, kind)
            mg_ = ss.margins(c.tf * m.gvd, 1, 1e6)
            print(f"  {kind:<6} at {fc:4.0f} Hz: crossover {mg_['fc']:5.0f} Hz, phase margin {mg_['pm']:5.1f}, gain margin " + (f"{mg_['gm_db']:.1f} dB" if mg_["gm_db"] else "n/a"))
        except ValueError as exc:
            print(f"  {kind:<6} at {fc:4.0f} Hz: {str(exc)[:60]}")
comp, mgn = ss.auto_compensator(m.gvd, fmax, 60)
print(f"  automatic choice: {comp.to_text()} -> crossover {mgn['fc']:.0f} Hz, phase margin {mgn['pm']:.0f} deg, gain margin {mgn['gm_db']:.0f} dB")
ss.plot_loop(m.gvd, comp, fmax=50e3, save=out("26_boost_loop.png"), title="Boost converter")

# 4. closed loop and a load step
buck = designs["buck"]
text = buck.netlist("auto", tstop=3e-3).replace(".tran", ".change 1.5m Rload 1.6\n.tran", 1)
res = netlist.parse(text).run()
res = res if hasattr(res, "data") else res[0]
t, v = np.array(res.t), np.array(res.data["V(out)"])
print(f"\nbuck, {buck.compensator.to_text()}, load step 5 A -> 7.5 A at 1.5 ms: output {v[(t > 1.4e-3) & (t < 1.5e-3)].mean():.3f} V before, "
      f"minimum {v[t > 1.5e-3].min():.3f} V, {v[t > 2.7e-3].mean():.3f} V after")

# 5. magnetics
st = boost.stress
ind = mg.design_inductor(boost.parts["L"], st["iL_peak"], st["iL_rms"], 100e3, di_pp=2 * (st["iL_peak"] - st["iL_avg"]))
print("\nboost inductor:\n" + ind.to_text() + "\nnetlist line: " + ind.spice_line("L1", "in", "sw"))
fly = designs["flyback"]
print("\nflyback transformer:\n" + mg.design_flyback_transformer(fly.parts["Lm"], fly.stress["i_primary_peak"], fly.stress["i_primary_peak"] * 0.55, fly.parts["n"], 100e3, 2.0).to_text())

# 6. LLC gain and DAB power
llc, dab = designs["llc"], designs["dab"]
fn, g = llc.gain_curve()
phis = np.linspace(0.0, 0.5, 101)
p_dab = 400 * (dab.parts["n"] * 400) * (2 * math.pi * phis) * (math.pi - 2 * math.pi * phis) / (2 * math.pi ** 2 * 50e3 * dab.parts["L"])
print(f"\nLLC: unity gain at resonance, {g.max():.2f} peak below it; DAB: {dab.parts['L'] * 1e6:.1f} uH gives 2 kW at {360 * dab.duty:.0f} degrees")
r_llc = llc.run("open")
tl, vl = np.array(r_llc.t), np.array(r_llc.data["V(out)"])
print(f"  LLC simulated output {vl[tl > 0.6 * tl[-1]].mean():.1f} V (target 48 V)")

# 7. proportional-resonant tracking
pr = netlist.parse("""B1 SINE ref amp=1 freq=50
B2 SUM err ref yd signs=+-
B3 PR u err kp=0.5 kr=200 f0=50 fc=2
B4 LOWPASS y u fc=2000
B5 DELAY yd y
R1 a 0 1
V1 a 0 DC 0
.tran 20u 0.4
""").run()
pr = pr if hasattr(pr, "data") else pr[0]
tp = np.array(pr.t)
print(f"\nPR controller: tracking error {np.abs(np.array(pr.data['err'])[tp > 0.3]).max():.4f} of a 1.0 reference (a proportional gain alone leaves 0.67)")

with plotstyle.style():
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.8))
    ax[0].plot(t * 1e3, v)
    ax[0].set(xlabel="time (ms)", ylabel="V(out)", title="Buck, closed loop, load step at 1.5 ms")
    ax[1].plot(fn, g)
    ax[1].set(xlabel="fs / fr", ylabel="gain", title="LLC voltage gain (FHA)")
    ax[2].plot(360 * phis, p_dab / 1e3)
    ax[2].set(xlabel="phase shift (deg)", ylabel="power (kW)", title="DAB power transfer")
    fig.tight_layout()
    fig.savefig(out("26_converters.png"), dpi=140)
print("figures written to examples/output/")
