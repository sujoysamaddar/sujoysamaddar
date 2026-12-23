"""Periodic steady-state analysis (PLECS "steady-state analysis" / SPICE ".tran with shooting").

    from openpe.steady import steady_state
    ss = steady_state(circuit, period=1/100e3, dt=25e-9)
    ss.results          # one converged switching period (Results)
    ss.iterations, ss.error, ss.converged
    ss.state            # {"C1": 12.0, "L1": 3.1, ...} periodic initial conditions

The capacitor voltages and inductor currents at the start of a period are the
unknowns of a shooting method: ``x_end = F(x_start)`` is one simulated
period.  The fixed point ``x = F(x)`` is found with Anderson acceleration,
which converges in a handful of periods where plain time stepping needs
thousands (a converter with a 100 ms settling time at 100 kHz needs ~10^4
periods; shooting needs ~10).

Control blocks keep internal state (integrators ...) that cannot be set
from outside, so when the circuit contains control blocks with state the
function falls back to ``mode="settle"``: simulate until two successive
periods agree, with the energy storage initialised from the shooting guess.
"""
from dataclasses import dataclass, field

import numpy as np

from ..core import elements as el


@dataclass
class SteadyState:
    results: object
    state: dict
    iterations: int
    error: float
    converged: bool
    mode: str
    history: list = field(default_factory=list)

    def __repr__(self):
        return (f"SteadyState({self.mode}, {'converged' if self.converged else 'NOT converged'} after "
                f"{self.iterations} periods, state error {self.error:.2e})")


def _storage(circuit):
    return [e for e in circuit.elements if isinstance(e, (el.Capacitor, el.Inductor))]


def _end_state(res, circuit):
    out = {}
    for e in _storage(circuit):
        if isinstance(e, el.Capacitor):
            out[e.name] = float(res.voltage_across(e.name)[-1])
        else:
            out[e.name] = float(res[f"I({e.name})"][-1])
    return out


def _set_state(circuit, state):
    for e in circuit.elements:
        if e.name in state:
            e.ic = float(state[e.name])


def steady_state(circuit, period, dt, tol=1e-4, max_iter=60, method="trap", mode="auto",
                 settle_periods=400, anderson=4, **sim_kw):
    """Periodic steady state of ``circuit`` driven with fundamental ``period`` (s).

    ``tol`` is the relative state mismatch between the start and end of the
    period (relative to the largest state magnitude).  Returns a :class:`SteadyState`.
    """
    period, dt = float(period), float(dt)
    if period <= 0 or dt <= 0 or dt > period / 4:
        raise ValueError("need period > 0 and dt <= period/4")
    c = circuit.copy()
    stateful_blocks = [b for b in c.blocks if getattr(b, "state_names", None) or
                       type(b).__name__ in ("PI", "PID", "Integrator", "TransferFunction", "LowPass", "PR",
                                            "SOGI", "MovingAverage", "RMSMeter", "MPPT", "RateLimiter")]
    if mode == "auto":
        mode = "settle" if stateful_blocks else "shooting"
    store = _storage(c)
    if not store:
        raise ValueError("circuit has no capacitors or inductors: nothing to settle")
    keys = [e.name for e in store]
    kw = dict(method=method, **sim_kw)

    def one_period(state):
        cc = c.copy()
        _set_state(cc, state)
        res = cc.simulate(dt, period, **kw)
        return res, _end_state(res, cc)

    x = {k: float(getattr(e, "ic", 0.0)) for k, e in zip(keys, store)}
    hist = []
    if mode == "settle":
        res = None
        prev = None
        for it in range(1, settle_periods + 1):
            res, xe = one_period(x)
            x = xe
            _set_state(c, x)                       # carries energy storage; control blocks keep their own state
            err = _rel_err(prev, xe) if prev is not None else np.inf
            hist.append(err)
            prev = xe
            if err < tol:
                return SteadyState(res, x, it, err, True, mode, hist)
        return SteadyState(res, x, settle_periods, hist[-1], False, mode, hist)

    xs, fs = [], []                                 # Anderson history
    v = np.array([x[k] for k in keys])
    res = None
    for it in range(1, max_iter + 1):
        res, xe = one_period(dict(zip(keys, v)))
        g = np.array([xe[k] for k in keys])
        r = g - v
        scale = max(np.max(np.abs(g)), 1e-12)
        err = float(np.max(np.abs(r)) / scale)
        hist.append(err)
        if err < tol:
            return SteadyState(res, {k: float(x_) for k, x_ in zip(keys, g)}, it, err, True, mode, hist)
        xs.append(v.copy())
        fs.append(r.copy())
        xs, fs = xs[-(anderson + 1):], fs[-(anderson + 1):]
        if len(xs) > 1:
            dF = np.array([fs[i + 1] - fs[i] for i in range(len(fs) - 1)]).T
            dX = np.array([xs[i + 1] - xs[i] for i in range(len(xs) - 1)]).T
            gamma, *_ = np.linalg.lstsq(dF, r, rcond=None)
            v = v + r - (dX + dF) @ gamma
        else:
            v = g
    return SteadyState(res, {k: float(x_) for k, x_ in zip(keys, v)}, max_iter, hist[-1], False, mode, hist)


def _rel_err(a, b):
    if a is None:
        return np.inf
    scale = max(max(abs(x) for x in b.values()), 1e-12)
    return max(abs(a[k] - b[k]) for k in b) / scale
