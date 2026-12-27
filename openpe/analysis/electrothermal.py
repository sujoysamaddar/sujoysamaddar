"""Electro-thermal coupling: junction temperature feeds back into the on-resistance, which changes the losses.

    from openpe.analysis.electrothermal import electrothermal
    r = electrothermal(circuit, {"S1": {"rth": 1.2, "tc_ron": 0.006}, "D1": {"rth": 2.0}}, dt=1e-7, t_end=2e-3, window=0.5e-3, ta=60.0)
    r.tj["S1"], r.loss["S1"], r.converged, r.runaway, r.history, r.results

Each listed switch / diode has a steady-state junction-to-ambient thermal resistance ``rth`` (K/W, or ``stages=[(r, c), ...]`` Foster stages whose resistances add up) and a temperature
coefficient of its on-resistance ``tc_ron`` (1/K; about 0.004 - 0.008 for silicon MOSFETs, 0 for IGBT-like constant drops).  The loop runs the transient, takes the mean device power over
``window`` (conduction loss ``v i`` plus the switching energies), sets ``Tj = Ta + Rth P`` and ``Ron(Tj) = Ron(25 C) (1 + tc_ron (Tj - 25))``, and repeats until Tj changes by less than ``tol`` kelvin.
Positive feedback that does not settle (``Tj`` above ``tj_max`` or growing every iteration) is reported as thermal runaway.  Thermal time constants are not simulated in the loop (it finds the steady
state); the final run's ``junction_temperature`` waveform follows from :meth:`openpe.core.results.Results.junction_temperature` with the Foster stages.
"""
from dataclasses import dataclass, field

import numpy as np


@dataclass
class ElectroThermalResult:
    tj: dict                          # final junction temperature per device (deg C)
    loss: dict                        # mean power dissipated per device (W)
    ron: dict                         # final on-resistance per device (ohm)
    converged: bool
    runaway: bool
    iterations: int
    history: list = field(default_factory=list)       # per iteration: {device: Tj}
    results: object = None            # Results of the last transient

    def to_text(self):
        lines = [f"electro-thermal loop: {'converged' if self.converged else 'NOT converged'}{' (thermal runaway)' if self.runaway else ''} after {self.iterations} iteration(s)"]
        for d in self.tj:
            lines.append(f"  {d:<10} Tj {self.tj[d]:7.1f} C   loss {self.loss[d]:8.3f} W   Ron {self.ron[d] * 1e3:9.4f} mohm")
        return "\n".join(lines)


def _device_power(res, name, window):
    r = res.last(window) if window else res
    t = np.asarray(r.t, float)
    p = float(np.mean(np.asarray(r.voltage_across(name) * r[f"I({name})"], float)))
    key = f"Esw({name})"
    if key in r.data and len(t) > 1:
        e = np.asarray(r.data[key], float)
        p += float((e[-1] - e[0]) / (t[-1] - t[0]))
    return p


def electrothermal(circuit, devices, dt, t_end, window=None, ta=25.0, tref=25.0, iterations=12, tol=0.05, tj_max=250.0, **sim_kw):
    """Iterate the transient and the junction temperatures to the steady-state operating point; see the module docstring."""
    cfg = {}
    for name, d in devices.items():
        stages = d.get("stages")
        rth = float(sum(r for r, _ in stages)) if stages else d.get("rth")
        if rth is None or rth <= 0:
            raise ValueError(f"{name}: give rth (K/W) or stages=[(r, c), ...]")
        cfg[name] = (rth, float(d.get("tc_ron", 0.0)))
    nominal = {}
    for name in devices:
        e = next((x for x in circuit.elements if x.name == name), None)
        if e is None:
            raise ValueError(f"{name!r} is not an element of the circuit: list switches and diodes by their names")
        if not hasattr(e, "ron"):
            raise ValueError(f"{name}: only switches and diodes have an on-resistance to update")
        nominal[name] = float(e.ron)
    tj = {n: float(ta) for n in devices}
    history, prev_dev, grew = [], None, 0
    res, loss = None, {}
    for it in range(1, iterations + 1):
        c = circuit.copy()
        for name, (rth, tc) in cfg.items():
            e = next(x for x in c.elements if x.name == name)
            e.ron = nominal[name] * max(1.0 + tc * (tj[name] - tref), 0.05)
        res = c.simulate(dt, t_end, **sim_kw)
        loss = {n: _device_power(res, n, window) for n in devices}
        new = {n: ta + cfg[n][0] * loss[n] for n in devices}
        dev = max(abs(new[n] - tj[n]) for n in devices)
        history.append(dict(new))
        runaway = any(v > tj_max for v in new.values())
        grew = grew + 1 if (prev_dev is not None and dev > prev_dev * 0.999 and dev > tol) else 0
        tj = new
        if runaway:
            return ElectroThermalResult(tj, loss, {n: nominal[n] * (1 + cfg[n][1] * (tj[n] - tref)) for n in devices}, False, True, it, history, res)
        if dev < tol:
            return ElectroThermalResult(tj, loss, {n: nominal[n] * (1 + cfg[n][1] * (tj[n] - tref)) for n in devices}, True, False, it, history, res)
        if grew >= 3:
            return ElectroThermalResult(tj, loss, {n: nominal[n] * (1 + cfg[n][1] * (tj[n] - tref)) for n in devices}, False, True, it, history, res)
        prev_dev = dev
    return ElectroThermalResult(tj, loss, {n: nominal[n] * (1 + cfg[n][1] * (tj[n] - tref)) for n in devices}, False, False, iterations, history, res)
