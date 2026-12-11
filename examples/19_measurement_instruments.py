"""Virtual measurement instruments on a buck converter (openpe.instruments).

circuits/instrumented_buck.net declares a bench of meters with .meter lines: voltmeter, ammeter,
wattmeter, power analyser (with THD), scope, spectrum analyser, energy meter, a logic indicator,
a bar gauge and a CSV logger.  This script reads them after the run, prints the bench report and
plots the logged waveform against the spectrum.

Shows: .meter directives, openpe.instruments.read_all / Reading, measurement windows.
"""
import os

import matplotlib
from _common import out

import openpe as pe
from openpe import instruments as I

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

path = os.path.join(os.path.dirname(__file__), "..", "circuits", "instrumented_buck.net")
nl = pe.load_netlist(path)
res = nl.run()
bench, warns = I.read_all(res.last(2e-3), nl.meters)
for w in warns:
    print("warning:", w)
print(I.report(bench))

# the logger wrote instrumented_buck.csv next to the working directory; plot its first samples
logged = os.path.join(os.getcwd(), "instrumented_buck.csv")
if os.path.exists(logged):
    import numpy as np
    data = np.genfromtxt(logged, delimiter=",", names=True)
    fig, ax = plt.subplots(2, 1, figsize=(8, 6))
    ax[0].plot(data["t"] * 1e3, data["V_out"] if "V_out" in data.dtype.names else data[data.dtype.names[1]])
    ax[0].set(xlabel="t (ms)", ylabel="V(out) (V)", title="Logged output voltage")
    ax[1].plot(res.t * 1e3, res["I(L1)"], lw=0.8)
    ax[1].set(xlabel="t (ms)", ylabel="I(L1) (A)")
    fig.tight_layout()
    fig.savefig(out("19_instruments.png"), dpi=120)
    os.remove(logged)
print("plot written to", out("19_instruments.png"))
