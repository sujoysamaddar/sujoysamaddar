"""Speed benchmark: ``python -m openpe bench``.

Times three workloads and prints steps per second: a closed-loop buck converter (control-dominated, small matrix), an RC / RL ladder with
hundreds of nodes (element-count and matrix-size dominated), and a switched converter in DCM with adaptive stepping.  ``banks`` and the sparse
solver can be switched off to see their effect on the same machine.
"""
import time

import openpe as pe
from openpe.core.simulator import Simulator


def buck():
    c = pe.Circuit("buck")
    c.V("Vin", "in", "0", 48)
    c.S("Q", "in", "sw", "g")
    c.D("D", "0", "sw")
    c.L("L", "sw", "out", 100e-6)
    c.C("C", "out", "0", 100e-6)
    c.R("R", "out", "0", 6.0)
    c.add(pe.VoltageSensor("vo", "out"), pe.Constant("vref", 12.0), pe.Sum("e", ["vref", "vo"], "+-"),
          pe.PI("d", "e", kp=0.02, ki=60, lo=0, hi=0.9), pe.PWM("g", "d", 100e3))
    return c


def ladder(n):
    c = pe.Circuit("ladder")
    c.V("Vin", "n0", "0", 10.0)
    c.S("Q", "n0", "m", "g")
    c.add(pe.Constant("d", 0.5), pe.PWM("g", "d", 20e3))
    prev = "m"
    for k in range(n):
        c.R(f"R{k}", prev, f"n{k + 1}", 10.0)
        c.C(f"C{k}", f"n{k + 1}", "0", 1e-6)
        if k % 5 == 0:
            c.L(f"L{k}", f"n{k + 1}", f"p{k}", 1e-5)
            c.R(f"Rp{k}", f"p{k}", "0", 50.0)
        prev = f"n{k + 1}"
    c.R("Rl", prev, "0", 1e3)
    c.D("D", "0", "m")
    return c


def time_run(circuit, dt, t_end, **kw):
    t0 = time.perf_counter()
    sim = Simulator(circuit, dt, t_end, **kw)
    sim.run()
    wall = time.perf_counter() - t0
    return int(round(t_end / dt)) / wall, wall


def run(quick=False, verbose=True):
    """Returns {name: (steps_per_second, wall_seconds)}."""
    cases = [("buck, closed loop", buck, 0.2e-6, 1e-3 if quick else 3e-3, {}),
             ("buck, adaptive (5 steps per period)", buck, 2e-6, 4e-3 if quick else 12e-3, {"adaptive": True}),
             ("ladder 200 nodes", lambda: ladder(200), 2e-6, 0.5e-3 if quick else 1e-3, {}),
             ("ladder 600 nodes", lambda: ladder(600), 2e-6, 0.5e-3 if quick else 1e-3, {}),
             ("ladder 1500 nodes", lambda: ladder(1500), 2e-6, 0.25e-3 if quick else 0.5e-3, {})]
    out = {}
    for name, mk, dt, t_end, kw in cases:
        sps, wall = time_run(mk(), dt, t_end, **kw)
        out[name] = (sps, wall)
        if verbose:
            print(f"{name:<40}{sps:12.0f} steps/s   ({wall:.2f} s)")
    return out
